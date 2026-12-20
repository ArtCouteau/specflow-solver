import math
from pathlib import Path

import pytest
import torch

from specflow.equation import Equation
from specflow.integrators import IFRK4, RK4, Integrator
from specflow.mesh import Mesh
from specflow.outputs import Outputs
from specflow.run_info import RunInfo
from specflow.simulation import Simulation
from specflow.terms import Drag

VELOCITY = "velocity"
POINTS = 16
DRAG = 0.7
END = 0.8


def run(scheme: type[Integrator], time_step: float, directory: Path) -> float:
    mesh = Mesh(POINTS, 2 * math.pi, 2)
    generator = torch.Generator().manual_seed(0)
    physical = torch.randn(2, POINTS, POINTS, generator=generator, dtype=mesh.dtype)
    initial = (
        mesh.decomposition.to_spectral(physical.to(mesh.device)) * mesh.nyquist_mask
    )
    simulation = Simulation(mesh, [Equation(VELOCITY, [Drag(DRAG)])], scheme(time_step))

    final = simulation.run(
        {VELOCITY: initial}, END, Outputs(directory, RunInfo({}), [])
    )[VELOCITY]

    expected = math.exp(-DRAG * END) * initial
    difference = (final - expected).abs().square().sum().sqrt().item()
    return difference / expected.abs().square().sum().sqrt().item()


@pytest.mark.quick
def test_ifrk4_decays_as_the_exponential_to_round_off(tmp_path: Path) -> None:
    error = run(IFRK4, 0.03, tmp_path)

    assert error <= 1e-12


@pytest.mark.quick
def test_rk4_decays_as_the_exponential_at_fourth_order(tmp_path: Path) -> None:
    coarse = run(RK4, 0.1, tmp_path)
    fine = run(RK4, 0.05, tmp_path)

    assert abs(math.log2(coarse / fine) - 4) <= 0.1
