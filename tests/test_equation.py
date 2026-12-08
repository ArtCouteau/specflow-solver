import math
from collections.abc import Mapping
from typing import override

import torch

from specflow.equation import Equation
from specflow.graph.expressions import Expression, Capture
from specflow.graph.plan import evaluate
from specflow.graph.state import State
from specflow.mesh import Mesh
from specflow.numerics.spectral import Divergence, Project
from specflow.terms import Diffusion, NonlinearTerm

TOLERANCE = 1e-12


def make_mesh(points: int, dimension: int, length: float = 2 * math.pi) -> Mesh:
    return Mesh(points, length, dimension)


def random_spectral(mesh: Mesh, *components: int, seed: int = 0) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    shape = (*components, *mesh.physical_shape)
    field_physical = torch.randn(shape, generator=generator, dtype=mesh.dtype)
    return mesh.decomposition.to_spectral(field_physical)


def assert_close(actual: torch.Tensor, expected: torch.Tensor) -> None:
    scale = max(expected.abs().max().item(), 1.0)
    assert (actual - expected).abs().max().item() <= TOLERANCE * scale


class Source(NonlinearTerm):
    def __init__(self, variable: str, source: torch.Tensor) -> None:
        self.variable = variable
        self.source = Capture("source", source)

    @override
    def contribution(
        self, state: Mapping[str, Expression], time: Expression
    ) -> Expression:
        return self.source * (1.0 + time) + state[self.variable] ** 2


def test_contributions_sum_to_the_tendency() -> None:
    mesh = make_mesh(16, 1)
    source = Source("scalar", random_spectral(mesh, seed=1))
    equation = Equation("scalar", [Diffusion(0.3), source])
    state = State(mesh, ["scalar"])
    values = state.populate(time=0.5, scalar=random_spectral(mesh))
    time = state["time"]

    nonlinear = equation.nonlinear_tendency(state, time)
    contributions = [equation.contribution(t, state, time) for t in equation.terms]

    tendency = equation.linear_operator() * state["scalar"] + nonlinear
    total = sum((evaluate(c, mesh, values) for c in contributions), torch.zeros(()))
    assert_close(total, evaluate(tendency, mesh, values))
    assert_close(
        evaluate(nonlinear, mesh, values),
        evaluate(source.contribution(state, time), mesh, values),
    )


def test_projection_applies_to_each_contribution_and_the_nonlinear_tendency() -> None:
    mesh = make_mesh(8, 2)
    velocity_spectral = random_spectral(mesh, 2)
    source = Source("velocity", random_spectral(mesh, 2, seed=1))
    diffusion = Diffusion(0.3)
    equation = Equation("velocity", [diffusion, source], projection=Project)
    state = State(mesh, ["velocity"])
    values = state.populate(time=0.0, velocity=velocity_spectral)
    time = state["time"]

    nonlinear = equation.nonlinear_tendency(state, time)
    nonlinear_spectral = evaluate(nonlinear, mesh, values)
    contributions = {
        name: evaluate(equation.contribution(term, state, time), mesh, values)
        for name, term in {"source": source, "diffusion": diffusion}.items()
    }

    source_spectral = evaluate(source.contribution(state, time), mesh, values)
    multiplier = evaluate(diffusion.multiplier, mesh)
    expected_source = evaluate(Project(Capture("field", source_spectral)), mesh)
    expected_diffusion = evaluate(
        Project(Capture("field", multiplier * values["velocity"])), mesh
    )
    assert_close(nonlinear_spectral, expected_source)
    assert_close(contributions["source"], expected_source)
    assert_close(contributions["diffusion"], expected_diffusion)
    divergence = evaluate(
        Divergence(Capture("field", contributions["diffusion"])), mesh
    )
    assert_close(divergence, torch.zeros(()))
