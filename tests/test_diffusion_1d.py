import math
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import h5py
import pytest
import torch

from specflow import flows
from specflow.decomposition import SerialDecomposition
from specflow.equation import Equation
from specflow.integrators import IFRK4, RK4, FixedTimeStep
from specflow.mesh import Mesh
from specflow.outputs import TIME_SERIES_NAME
from specflow.simulation import Simulation
from specflow.terms import Diffusion

POINTS = 16
DIFFUSIVITY = 0.5
AMPLITUDES = {1: 1.0, 2: -0.5, 3: 0.25}
CASE = Path(__file__).resolve().parents[1] / "cases" / "diffusion_1d.py"
CASE_TIMES = [0.0, 0.5, 1.0, 1.5, 2.0]
CASE_STEPS = [0, 10, 20, 30, 40]


@dataclass(frozen=True)
class CaseRun:
    output: Path
    log: str


@pytest.fixture(scope="module")
def case_run(tmp_path_factory: pytest.TempPathFactory) -> CaseRun:
    path = tmp_path_factory.mktemp("diffusion_1d") / "output"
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
    return Mesh(POINTS, 2 * math.pi, 1, SerialDecomposition(POINTS, 1))


def exact_spectral(mesh: Mesh, time: float) -> torch.Tensor:
    solution_physical = flows.diffusion_1d_physical(mesh, AMPLITUDES, DIFFUSIVITY, time)
    return mesh.decomposition.to_spectral(solution_physical)


def norm(field_spectral: torch.Tensor) -> float:
    return field_spectral.abs().square().sum().sqrt().item()


def run(scheme: type[RK4], time_step: float, end: float) -> float:
    mesh = make_mesh()
    equation = Equation("transport", "scalar", [Diffusion(mesh, "scalar", DIFFUSIVITY)])
    simulation = Simulation(mesh, [equation], scheme(FixedTimeStep(time_step)))
    state = {"scalar": exact_spectral(mesh, 0.0)}

    final = simulation.run(state, end)

    expected_spectral = exact_spectral(mesh, end)
    return norm(final["scalar"] - expected_spectral) / norm(expected_spectral)


def test_ifrk4_is_exact_to_round_off() -> None:
    assert run(IFRK4, 0.03, 0.8) <= 1e-12


def test_rk4_converges_at_fourth_order() -> None:
    coarse = run(RK4, 0.02, 0.8)
    fine = run(RK4, 0.01, 0.8)

    assert abs(math.log2(coarse / fine) - 4) <= 0.1


def test_the_case_writes_its_error_into_each_snapshot(case_output: Path) -> None:
    paths = sorted(case_output.glob("snapshot_*.h5"))

    assert len(paths) == len(CASE_STEPS)
    for path, step in zip(paths, CASE_STEPS, strict=True):
        with h5py.File(path, "r") as snapshot:
            assert snapshot.attrs["step"] == step
            group = snapshot["diagnostics"]
            assert isinstance(group, h5py.Group)
            assert sorted(group) == ["error"]
            assert read_dataset(snapshot, "diagnostics/error").item() <= 1e-12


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


def test_the_case_writes_no_time_series(case_output: Path) -> None:
    assert not (case_output / TIME_SERIES_NAME).exists()
