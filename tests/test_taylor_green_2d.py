import math
import subprocess
import sys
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
from specflow.outputs import TIME_SERIES_NAME
from specflow.simulation import Simulation
from specflow.terms import Diffusion, DivergenceAdvection

POINTS = 16
LENGTH = 1.0
VISCOSITY = 0.025
CASE = Path(__file__).resolve().parents[1] / "cases" / "taylor_green_2d.py"
CASE_TIMES = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
CASE_DIAGNOSTICS = ["divergence", "error"]
CASE_ERROR = 1e-6


@pytest.fixture(scope="module")
def case_output(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("taylor_green_2d") / "output"
    subprocess.run(
        [sys.executable, str(CASE), "--output", str(path)],
        check=True,
        capture_output=True,
    )
    return path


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


def test_the_case_writes_its_diagnostics_into_each_snapshot(
    case_output: Path,
) -> None:
    paths = sorted(case_output.glob("snapshot_*.h5"))

    assert len(paths) == len(CASE_TIMES)
    for path in paths:
        with h5py.File(path, "r") as snapshot:
            group = snapshot["diagnostics"]
            assert isinstance(group, h5py.Group)
            assert sorted(group) == CASE_DIAGNOSTICS
            assert read_dataset(snapshot, "diagnostics/error").item() <= CASE_ERROR
            divergence = read_dataset(snapshot, "diagnostics/divergence").item()
            assert divergence <= 1e-12


def test_the_case_builds_its_time_series_from_the_snapshots(case_output: Path) -> None:
    with h5py.File(case_output / TIME_SERIES_NAME, "r") as series:
        assert sorted(series) == sorted(["step", "time", *CASE_DIAGNOSTICS])
        assert read_dataset(series, "time").tolist() == CASE_TIMES
        assert read_dataset(series, "error").max().item() <= CASE_ERROR
        assert read_dataset(series, "divergence").max().item() <= 1e-12
