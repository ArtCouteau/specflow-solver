import math
from pathlib import Path

import pytest
import torch

from fields import make_mesh
from specflow.equation import Equation
from specflow.integrators import IFRK4, RK4, Integrator
from specflow.mesh import Mesh
from specflow.outputs import Outputs
from specflow.physics import flows
from specflow.run_info import RunInfo
from specflow.simulation import Simulation
from specflow.terms import Diffusion

SCALAR = "scalar"
POINTS = 16
DIFFUSIVITY = 0.5
AMPLITUDES = {1: 1.0, 2: -0.5, 3: 0.25}
TOLERANCE = 1e-12
ORDER_TOLERANCE = 0.1


def exact_spectral(mesh: Mesh, time: float) -> torch.Tensor:
    solution_physical = flows.diffusion_1d_physical(mesh, AMPLITUDES, DIFFUSIVITY, time)
    return mesh.decomposition.to_spectral(solution_physical)


def norm(field_spectral: torch.Tensor) -> float:
    return field_spectral.abs().square().sum().sqrt().item()


def run(
    scheme: type[Integrator], time_step: float, end: float, directory: Path
) -> float:
    mesh = make_mesh(POINTS, 1)
    equation = Equation(SCALAR, [Diffusion(DIFFUSIVITY)])
    simulation = Simulation(mesh, [equation], scheme(time_step))

    final_spectral = simulation.run(
        {SCALAR: exact_spectral(mesh, 0.0)}, end, Outputs(directory, RunInfo({}), [])
    )[SCALAR]

    expected_spectral = exact_spectral(mesh, end)
    return norm(final_spectral - expected_spectral) / norm(expected_spectral)


@pytest.mark.fast
def test_ifrk4_is_exact_to_round_off(tmp_path: Path) -> None:
    error = run(IFRK4, 0.03, 0.8, tmp_path)

    assert error == pytest.approx(0, abs=TOLERANCE)


@pytest.mark.fast
def test_rk4_converges_at_fourth_order(tmp_path: Path) -> None:
    coarse = run(RK4, 0.02, 0.8, tmp_path)
    fine = run(RK4, 0.01, 0.8, tmp_path)

    assert math.log2(coarse / fine) == pytest.approx(4, abs=ORDER_TOLERANCE)
