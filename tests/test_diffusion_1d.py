import math
import subprocess
import sys
from pathlib import Path

import h5py
import torch

from specflow import flows
from specflow.decomposition import SerialDecomposition
from specflow.equation import Equation
from specflow.integrators import IFRK4, RK4, FixedTimeStep
from specflow.mesh import Mesh
from specflow.simulation import Simulation
from specflow.terms import Diffusion

CASE = Path(__file__).resolve().parents[1] / "cases" / "diffusion_1d.py"
CASE_SNAPSHOTS = 5
POINTS = 16
DIFFUSIVITY = 0.5
AMPLITUDES = {1: 1.0, 2: -0.5, 3: 0.25}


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
            assert isinstance(error, h5py.Dataset)
            assert error[()] <= 1e-12
            assert error.attrs["diffusivity"] == 0.1
    assert "relative error at t = 2" in logged
