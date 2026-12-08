import math
from pathlib import Path

import torch

from specflow.equation import Equation
from specflow.integrators import IFRK4, RK4, Integrator
from specflow.mesh import Mesh
from specflow.numerics.dealiasing import TwoThirdsProduct
from specflow.graph.plan import evaluate
from specflow.numerics.spectral import Divergence, Project
from specflow.outputs import Outputs
from specflow.physics import flows
from specflow.simulation import Simulation
from specflow.terms import AdvectionDivergenceFormVector, Diffusion

VELOCITY = "velocity"
POINTS = 16
LENGTH = 1.0
VISCOSITY = 0.025


def make_mesh() -> Mesh:
    return Mesh(POINTS, LENGTH, 2)


def exact_spectral(mesh: Mesh, time: float) -> torch.Tensor:
    velocity_physical = flows.taylor_green_2d_physical(mesh, VISCOSITY, time)
    return mesh.decomposition.to_spectral(velocity_physical)


def norm(mesh: Mesh, field_spectral: torch.Tensor) -> float:
    squares = field_spectral.abs().square() * mesh.parseval_weights
    return math.sqrt(mesh.decomposition.sum(squares).sum().item())


def run(
    scheme: type[Integrator], time_step: float, end: float, directory: Path
) -> tuple[float, float]:
    mesh = make_mesh()
    terms = [
        Diffusion(VISCOSITY),
        AdvectionDivergenceFormVector(
            TwoThirdsProduct, variable=VELOCITY, velocity=VELOCITY
        ),
    ]
    equation = Equation(VELOCITY, terms, projection=Project)
    simulation = Simulation(mesh, [equation], scheme(time_step))
    outputs = Outputs(directory, end)

    simulation.run({VELOCITY: exact_spectral(mesh, 0.0)}, end, outputs)

    expected_spectral = exact_spectral(mesh, end)
    final_spectral = outputs.latest_snapshot(mesh).state[VELOCITY]
    error = norm(mesh, final_spectral - expected_spectral)
    divergence_spectral = evaluate(
        Divergence(simulation.state[VELOCITY]), mesh, {VELOCITY: final_spectral}
    )
    divergence = norm(mesh, divergence_spectral)
    return error / norm(mesh, expected_spectral), divergence


def test_ifrk4_is_exact_to_round_off(tmp_path: Path) -> None:
    error, divergence = run(IFRK4, 0.03, 0.8, tmp_path)

    assert error <= 1e-12
    assert divergence <= 1e-12


def test_rk4_converges_at_fourth_order(tmp_path: Path) -> None:
    coarse, _ = run(RK4, 0.02, 0.6, tmp_path / "coarse")
    fine, divergence = run(RK4, 0.01, 0.6, tmp_path / "fine")

    assert abs(math.log2(coarse / fine) - 4) <= 0.1
    assert divergence <= 1e-12
