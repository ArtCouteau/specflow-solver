import math

import torch

from specflow.equation import Equation
from specflow.integrators import IFRK4, RK4, FixedTimeStep, Integrator
from specflow.mesh import Mesh
from specflow.numerics.dealiasing import TwoThirdsProduct
from specflow.graph.expressions import Leaf
from specflow.graph.plan import evaluate
from specflow.graph.state import State
from specflow.numerics.spectral import Divergence, Project
from specflow.physics import flows
from specflow.simulation import Simulation
from specflow.terms import AdvectionDivergenceFormVector, Diffusion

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


def run(scheme: type[Integrator], time_step: float, end: float) -> tuple[float, float]:
    mesh = make_mesh()
    terms = [
        Diffusion(mesh, VISCOSITY),
        AdvectionDivergenceFormVector(
            TwoThirdsProduct, variable="velocity", velocity="velocity"
        ),
    ]
    equation = Equation("velocity", terms, projection=Project)
    simulation = Simulation(mesh, [equation], scheme(FixedTimeStep(time_step)))
    state = State(mesh, {"velocity": exact_spectral(mesh, 0.0)})

    final = simulation.run(state, end)

    expected_spectral = exact_spectral(mesh, end)
    error = norm(mesh, final["velocity"] - expected_spectral)
    divergence_spectral = evaluate(
        Divergence(Leaf("velocity", final["velocity"])), mesh
    )
    divergence = norm(mesh, divergence_spectral)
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
