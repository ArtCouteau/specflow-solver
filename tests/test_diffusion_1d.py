import math
from pathlib import Path

import pytest
import torch

from specflow.equation import Equation
from specflow.integrators import IFRK4, RK4, Integrator
from specflow.mesh import Mesh
from specflow.outputs import Outputs
from specflow.run_info import RunInfo
from specflow.physics import flows
from specflow.simulation import Simulation
from specflow.terms import Diffusion

SCALAR = "scalar"
POINTS = 16
DIFFUSIVITY = 0.5
AMPLITUDES = {1: 1.0, 2: -0.5, 3: 0.25}


def make_mesh() -> Mesh:
    return Mesh(POINTS, 2 * math.pi, 1)


def exact_spectral(mesh: Mesh, time: float) -> torch.Tensor:
    solution_physical = flows.diffusion_1d_physical(mesh, AMPLITUDES, DIFFUSIVITY, time)
    return mesh.decomposition.to_spectral(solution_physical)


def norm(field_spectral: torch.Tensor) -> float:
    return field_spectral.abs().square().sum().sqrt().item()


def run(
    scheme: type[Integrator], time_step: float, end: float, directory: Path
) -> float:
    mesh = make_mesh()
    equation = Equation(SCALAR, [Diffusion(DIFFUSIVITY)])
    simulation = Simulation(mesh, [equation], scheme(time_step))
    outputs = Outputs(directory, end, RunInfo({}))

    simulation.run({SCALAR: exact_spectral(mesh, 0.0)}, end, outputs)

    expected_spectral = exact_spectral(mesh, end)
    final_spectral = outputs.latest_snapshot(mesh).state[SCALAR]
    return norm(final_spectral - expected_spectral) / norm(expected_spectral)


@pytest.mark.quick
def test_ifrk4_is_exact_to_round_off(tmp_path: Path) -> None:
    assert run(IFRK4, 0.03, 0.8, tmp_path) <= 1e-12


@pytest.mark.quick
def test_rk4_converges_at_fourth_order(tmp_path: Path) -> None:
    coarse = run(RK4, 0.02, 0.8, tmp_path / "coarse")
    fine = run(RK4, 0.01, 0.8, tmp_path / "fine")

    assert abs(math.log2(coarse / fine) - 4) <= 0.1
