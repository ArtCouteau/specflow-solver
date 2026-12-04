import math
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import h5py
import pytest
import torch

from specflow import flows
from specflow.dealiasing import TwoThirdsDealiasing
from specflow.decomposition import SerialDecomposition
from specflow.equation import Equation
from specflow.integrators import IFRK4, RK4, FixedTimeStep
from specflow.mesh import Mesh
from specflow.outputs import TIME_SERIES_NAME, snapshots
from specflow.processing import diagnostics
from specflow.simulation import Simulation
from specflow.terms import Diffusion, DivergenceAdvection

POINTS = 16
LENGTH = 1.0
VISCOSITY = 0.025
CASE = Path(__file__).resolve().parents[1] / "cases" / "taylor_green_2d.py"
CASE_POINTS = 64
CASE_LENGTH = 2 * math.pi
CASE_TIMES = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
CASE_ERROR = 1e-6


@dataclass(frozen=True)
class CaseRun:
    output: Path
    log: str


@pytest.fixture(scope="module")
def case_run(tmp_path_factory: pytest.TempPathFactory) -> CaseRun:
    path = tmp_path_factory.mktemp("taylor_green_2d") / "output"
    completed = subprocess.run(
        [sys.executable, str(CASE), "--output", str(path)],
        check=True,
        capture_output=True,
        text=True,
    )
    return CaseRun(path, completed.stderr)


@pytest.fixture(scope="module")
def case_output(case_run: CaseRun) -> Path:
    return case_run.output


def read_dataset(file: h5py.File, name: str) -> torch.Tensor:
    dataset = file[name]
    assert isinstance(dataset, h5py.Dataset)
    return torch.as_tensor(dataset[()])


def make_mesh() -> Mesh:
    return Mesh(POINTS, LENGTH, 2, SerialDecomposition(POINTS, 2))


def exact_spectral(mesh: Mesh, time: float) -> torch.Tensor:
    velocity_physical = flows.taylor_green_2d_physical(mesh, VISCOSITY, time)
    return mesh.decomposition.to_spectral(velocity_physical)


def norm(mesh: Mesh, field_spectral: torch.Tensor) -> float:
    squares = field_spectral.abs().square() * mesh.parseval_weights
    return math.sqrt(mesh.decomposition.sum(squares).sum().item())


def run(scheme: type[RK4], time_step: float, end: float) -> tuple[float, float]:
    mesh = make_mesh()
    terms = [
        Diffusion(mesh, "velocity", VISCOSITY, components=(2,)),
        DivergenceAdvection(mesh, TwoThirdsDealiasing(mesh), "velocity"),
    ]
    equation = Equation("momentum", "velocity", terms, projection=mesh.project)
    simulation = Simulation(mesh, [equation], scheme(FixedTimeStep(time_step)))
    state = {"velocity": exact_spectral(mesh, 0.0)}

    final = simulation.run(state, end)

    expected_spectral = exact_spectral(mesh, end)
    error = norm(mesh, final["velocity"] - expected_spectral)
    divergence = norm(mesh, mesh.divergence(final["velocity"]))
    return error / norm(mesh, expected_spectral), divergence


def test_ifrk4_is_exact_to_round_off() -> None:
    error, divergence = run(IFRK4, 0.03, 0.8)

    assert error <= 1e-12
    assert divergence <= 1e-12


def test_rk4_converges_at_fourth_order() -> None:
    coarse, _ = run(RK4, 0.02, 0.6)
    fine, divergence = run(RK4, 0.01, 0.6)

    assert abs(math.log2(coarse / fine) - 4) <= 0.1
    assert divergence <= 1e-12


def read_series(path: Path) -> dict[str, torch.Tensor]:
    with h5py.File(path / TIME_SERIES_NAME, "r") as series:
        return {
            name: read_dataset(series, name)
            for name in map(str, series)
            if name != "commit"
        }


def test_the_case_writes_its_error_into_each_snapshot(case_output: Path) -> None:
    paths = sorted(case_output.glob("snapshot_*.h5"))

    assert len(paths) == len(CASE_TIMES)
    for path in paths:
        with h5py.File(path, "r") as snapshot:
            group = snapshot["diagnostics"]
            assert isinstance(group, h5py.Group)
            assert sorted(group) == ["error"]
            assert read_dataset(snapshot, "diagnostics/error").item() <= CASE_ERROR


def test_the_case_logs_its_error_at_each_output_time(case_run: CaseRun) -> None:
    logged = [line for line in case_run.log.splitlines() if "relative error" in line]

    expected: list[str] = []
    for path in sorted(case_run.output.glob("snapshot_*.h5")):
        with h5py.File(path, "r") as snapshot:
            time = torch.as_tensor(snapshot.attrs["time"]).item()
            error = read_dataset(snapshot, "diagnostics/error").item()
        expected.append(f"relative error at t = {time:g}: {error:.3e}")
    assert [line.split(": ", 1)[1] for line in logged] == expected
    assert len(expected) == len(CASE_TIMES)


def test_the_online_pass_writes_the_divergence_at_every_step(
    case_output: Path,
) -> None:
    series = read_series(case_output)

    assert sorted(series) == ["divergence", "step", "time"]
    assert torch.equal(series["step"], torch.arange(len(series["step"])))
    assert series["time"][[0, -1]].tolist() == [CASE_TIMES[0], CASE_TIMES[-1]]
    assert series["divergence"].max().item() <= 1e-12


def test_the_divergence_at_each_snapshot_equals_a_direct_call_on_its_state(
    case_output: Path,
) -> None:
    mesh = Mesh(CASE_POINTS, CASE_LENGTH, 2, SerialDecomposition(CASE_POINTS, 2))
    series = read_series(case_output)

    for snapshot in snapshots(case_output, mesh):
        row = series["step"].tolist().index(snapshot.step)
        expected = diagnostics.divergence_rms(mesh, snapshot.state["velocity"])
        assert torch.equal(series["divergence"][row], expected), snapshot.step
