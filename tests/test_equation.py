import math
from collections.abc import Mapping, Sequence
from typing import override

import torch

from specflow.equation import Equation
from specflow.graph.expressions import Expression, Input
from specflow.graph.plan import evaluate
from specflow.mesh import Mesh
from specflow.numerics.operations import Divergence, Project
from specflow.physics.stochastic import StochasticProcess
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


def time_tensor(mesh: Mesh, time: float) -> torch.Tensor:
    return torch.tensor(time, dtype=mesh.dtype, device=mesh.device)


class Source(NonlinearTerm):
    def __init__(self, variable: str, components: tuple[int, ...] = ()) -> None:
        self.variable = variable
        self.components = components

    @property
    @override
    def name(self) -> str:
        return "source"

    @property
    @override
    def reads(self) -> Mapping[str, tuple[int, ...]]:
        return {self.variable: self.components}

    @property
    @override
    def stochastic_processes(self) -> Sequence[StochasticProcess]:
        return ()

    @override
    def contribution(
        self, state: Mapping[str, Expression], time: Expression
    ) -> Expression:
        return Input("source") * (1.0 + time) + state[self.variable] ** 2


def test_diffusion_contribution_is_minus_diffusivity_times_k_squared() -> None:
    mesh = make_mesh(16, 1, length=0.7)
    scalar_spectral = random_spectral(mesh)
    equation = Equation("transport", "scalar", [Diffusion(mesh, "scalar", 0.3)])

    contributions = equation.contributions({"scalar": Input("scalar")}, Input("time"))

    expected = -0.3 * mesh.wavenumbers_squared * scalar_spectral
    assert list(contributions) == ["diffusion"]
    actual = evaluate(contributions["diffusion"], mesh, scalar=scalar_spectral)
    assert_close(actual, expected)


def test_contributions_sum_to_the_tendency() -> None:
    mesh = make_mesh(16, 1)
    source = Source("scalar")
    equation = Equation("transport", "scalar", [Diffusion(mesh, "scalar", 0.3), source])
    state, time = {"scalar": Input("scalar")}, Input("time")
    inputs = {
        "scalar": random_spectral(mesh),
        "source": random_spectral(mesh, seed=1),
        "time": time_tensor(mesh, 0.5),
    }

    nonlinear = equation.nonlinear_tendency(state, time)
    contributions = equation.contributions(state, time)

    tendency = equation.linear_operator() * state["scalar"] + nonlinear
    total = sum(
        (evaluate(c, mesh, **inputs) for c in contributions.values()), torch.zeros(())
    )
    assert_close(total, evaluate(tendency, mesh, **inputs))
    assert_close(
        evaluate(nonlinear, mesh, **inputs),
        evaluate(source.contribution(state, time), mesh, **inputs),
    )


def test_projection_applies_to_each_contribution_and_the_nonlinear_tendency() -> None:
    mesh = make_mesh(8, 2)
    velocity_spectral = random_spectral(mesh, 2)
    source = Source("velocity", (2,))
    diffusion = Diffusion(mesh, "velocity", 0.3, components=(2,))
    equation = Equation("momentum", "velocity", [diffusion, source], projection=Project)
    state, time = {"velocity": Input("velocity")}, Input("time")
    inputs = {
        "velocity": velocity_spectral,
        "source": random_spectral(mesh, 2, seed=1),
        "time": time_tensor(mesh, 0.0),
    }

    nonlinear_spectral = evaluate(
        equation.nonlinear_tendency(state, time), mesh, **inputs
    )
    contributions = {
        name: evaluate(contribution, mesh, **inputs)
        for name, contribution in equation.contributions(state, time).items()
    }

    source_spectral = evaluate(source.contribution(state, time), mesh, **inputs)
    multiplier = evaluate(diffusion.multiplier, mesh)
    field = Input("field")
    expected_source = evaluate(Project(field), mesh, field=source_spectral)
    expected_diffusion = evaluate(
        Project(field), mesh, field=multiplier * velocity_spectral
    )
    assert_close(nonlinear_spectral, expected_source)
    assert_close(contributions["source"], expected_source)
    assert_close(contributions["diffusion"], expected_diffusion)
    divergence = evaluate(Divergence(field), mesh, field=contributions["diffusion"])
    assert_close(divergence, torch.zeros(()))
