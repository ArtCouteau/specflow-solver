import math
from collections.abc import Mapping, Sequence
from typing import override

import pytest
import torch

from specflow.decomposition import SerialDecomposition
from specflow.equation import Equation
from specflow.mesh import Mesh
from specflow.stochastic import StochasticProcess
from specflow.terms import Diffusion, NonlinearTerm, State

TOLERANCE = 1e-12


def make_mesh(points: int, dimension: int, length: float = 2 * math.pi) -> Mesh:
    return Mesh(points, length, dimension, SerialDecomposition(points, dimension))


def random_spectral(mesh: Mesh, *components: int, seed: int = 0) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    shape = (*components, *mesh.physical_shape)
    field_physical = torch.randn(shape, generator=generator, dtype=mesh.dtype)
    return mesh.decomposition.to_spectral(field_physical)


def assert_close(actual: torch.Tensor, expected: torch.Tensor) -> None:
    scale = max(expected.abs().max().item(), 1.0)
    assert (actual - expected).abs().max().item() <= TOLERANCE * scale


class Source(NonlinearTerm):
    def __init__(
        self,
        variable: str,
        source_spectral: torch.Tensor,
        components: tuple[int, ...] = (),
    ) -> None:
        self.variable = variable
        self.source_spectral = source_spectral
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
    def contribution(self, state: State, time: float) -> torch.Tensor:
        return self.source_spectral * (1.0 + time) + state[self.variable] ** 2


def test_diffusion_contribution_is_minus_diffusivity_times_k_squared() -> None:
    mesh = make_mesh(16, 1, length=0.7)
    scalar_spectral = random_spectral(mesh)
    equation = Equation("transport", "scalar", [Diffusion(mesh, "scalar", 0.3)])

    contributions = equation.contributions({"scalar": scalar_spectral}, 0.0)

    expected = -0.3 * mesh.wavenumbers_squared * scalar_spectral
    assert list(contributions) == ["diffusion"]
    assert_close(contributions["diffusion"], expected)


def test_contributions_sum_to_the_tendency() -> None:
    mesh = make_mesh(16, 1)
    scalar_spectral = random_spectral(mesh)
    source = Source("scalar", random_spectral(mesh, seed=1))
    equation = Equation("transport", "scalar", [Diffusion(mesh, "scalar", 0.3), source])
    state = {"scalar": scalar_spectral}
    nonlinear_spectral = torch.full_like(scalar_spectral, math.nan)

    equation.nonlinear_tendency(state, 0.5, nonlinear_spectral)

    tendency_spectral = equation.linear_operator * scalar_spectral + nonlinear_spectral
    contributions = equation.contributions(state, 0.5)
    assert_close(sum(contributions.values(), torch.zeros(())), tendency_spectral)
    assert_close(nonlinear_spectral, source.contribution(state, 0.5))


def test_projection_applies_to_each_contribution_and_the_nonlinear_tendency() -> None:
    mesh = make_mesh(8, 2)
    velocity_spectral = random_spectral(mesh, 2)
    source = Source("velocity", random_spectral(mesh, 2, seed=1), (2,))
    diffusion = Diffusion(mesh, "velocity", 0.3, components=(2,))
    equation = Equation(
        "momentum", "velocity", [diffusion, source], projection=mesh.project
    )
    state = {"velocity": velocity_spectral}
    nonlinear_spectral = torch.empty_like(velocity_spectral)

    equation.nonlinear_tendency(state, 0.0, nonlinear_spectral)
    contributions = equation.contributions(state, 0.0)

    expected_source = mesh.project(source.contribution(state, 0.0))
    expected_diffusion = mesh.project(diffusion.multiplier * velocity_spectral)
    assert_close(nonlinear_spectral, expected_source)
    assert_close(contributions["source"], expected_source)
    assert_close(contributions["diffusion"], expected_diffusion)
    assert_close(mesh.divergence(contributions["diffusion"]), torch.zeros(()))


def test_a_contribution_is_that_of_its_term_among_the_contributions() -> None:
    mesh = make_mesh(8, 2)
    source = Source("velocity", random_spectral(mesh, 2, seed=1), (2,))
    diffusion = Diffusion(mesh, "velocity", 0.3, components=(2,))
    equation = Equation(
        "momentum", "velocity", [diffusion, source], projection=mesh.project
    )
    state = {"velocity": random_spectral(mesh, 2)}

    contributions = equation.contributions(state, 0.5)

    for term in ("diffusion", "source"):
        contribution = equation.contribution(term, state, 0.5)
        assert torch.equal(contribution, contributions[term])


def test_the_contribution_of_an_unknown_term_raises() -> None:
    mesh = make_mesh(8, 1)
    equation = Equation("transport", "scalar", [Diffusion(mesh, "scalar", 0.3)])

    with pytest.raises(ValueError, match="transport.*forcing"):
        equation.contribution("forcing", {"scalar": random_spectral(mesh)}, 0.0)


@pytest.mark.parametrize(
    "name", ["", "momentum/velocity", "Momentum", "scalar transport"]
)
def test_an_equation_accepts_any_name(name: str) -> None:
    assert Equation(name, "scalar", []).name == name


def test_an_equation_keeps_its_name() -> None:
    assert Equation("scalar_transport", "scalar", []).name == "scalar_transport"


def test_reads_merge_the_reads_of_the_terms() -> None:
    mesh = make_mesh(8, 1)
    terms = [Diffusion(mesh, "scalar", 0.1), Source("velocity", torch.zeros(()), (1,))]

    equation = Equation("transport", "scalar", terms)

    assert dict(equation.reads) == {"scalar": (), "velocity": (1,)}


def test_terms_reading_a_key_with_different_component_shapes_raise() -> None:
    mesh = make_mesh(8, 1)
    terms = [Diffusion(mesh, "scalar", 0.1), Source("scalar", torch.zeros(()), (1,))]

    with pytest.raises(ValueError, match="scalar.*component shapes"):
        Equation("transport", "scalar", terms)
