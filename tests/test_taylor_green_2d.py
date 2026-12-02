import math
import subprocess
import sys
from pathlib import Path

import h5py
import torch

from specflow import flows
from specflow.dealiasing import TwoThirdsDealiasing
from specflow.decomposition import SerialDecomposition
from specflow.equation import Equation
from specflow.integrators import IFRK4, RK4, FixedTimeStep
from specflow.mesh import Mesh
from specflow.simulation import Simulation
from specflow.terms import Diffusion, DivergenceAdvection

CASE = Path(__file__).resolve().parents[1] / "cases" / "taylor_green_2d.py"
CASE_SNAPSHOTS = 6
POINTS = 16
LENGTH = 1.0
VISCOSITY = 0.025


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


def test_the_case_writes_its_relative_error_into_each_snapshot(tmp_path: Path) -> None:
    output = tmp_path / "output"

    logged = subprocess.run(
        [sys.executable, str(CASE), "--output", str(output)],
        check=True,
        capture_output=True,
        text=True,
    ).stderr

    paths = sorted(output.glob("snapshot_*.h5"))
    assert len(paths) == CASE_SNAPSHOTS
    for path in paths:
        with h5py.File(path, "r") as snapshot:
            error = snapshot["diagnostics/error"]
            moments = snapshot["diagnostics/divergence_moments"]
            assert isinstance(error, h5py.Dataset)
            assert isinstance(moments, h5py.Dataset)
            assert error[()] <= 1e-12
            assert error.attrs["viscosity"] == 0.01
            assert moments.shape == (2,)
            assert moments[1] <= 1e-24
    assert "relative error at t = 5" in logged
