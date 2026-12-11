import math
from collections.abc import Mapping

import pytest
import torch

from specflow.equation import Equation
from specflow.graph.expressions import Capture
from specflow.graph.plan import evaluate
from specflow.graph.state import State
from specflow.mesh import Mesh
from specflow.numerics.dealiasing import TwoThirdsRule
from specflow.numerics.spectral import Divergence, Project
from specflow.terms import (
    Advection,
    AdvectionDivergenceFormScalar,
    AdvectionDivergenceFormVector,
    AdvectionRotationalFormVector,
)

POINTS = 12
TOLERANCE = 1e-12
DIMENSIONS = [2, 3]


def make_mesh(dimension: int) -> Mesh:
    return Mesh(POINTS, 2 * math.pi, dimension)


def band_limited_spectral(mesh: Mesh, *components: int, seed: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    shape = (*components, *mesh.physical_shape)
    field_physical = torch.randn(shape, generator=generator, dtype=mesh.dtype)
    field_spectral = mesh.decomposition.to_spectral(field_physical)
    band = mesh.wavenumbers_squared < (POINTS / 3) ** 2
    field_spectral.mul_(band)
    return field_spectral.div_(norm(mesh, field_spectral))


def velocity_spectral(mesh: Mesh, *leading: int, seed: int = 0) -> torch.Tensor:
    field_spectral = band_limited_spectral(mesh, *leading, mesh.dimension, seed=seed)
    projected_spectral = evaluate(Project(Capture("field", field_spectral)), mesh)
    return projected_spectral.div_(norm(mesh, projected_spectral))


def inner_product(
    mesh: Mesh, a_spectral: torch.Tensor, b_spectral: torch.Tensor
) -> float:
    products = (a_spectral.conj() * b_spectral).real * mesh.parseval_weights
    return mesh.decomposition.sum(products).sum().item()


def norm(mesh: Mesh, field_spectral: torch.Tensor) -> float:
    return math.sqrt(inner_product(mesh, field_spectral, field_spectral))


def advection(mesh: Mesh, variable: str = "velocity") -> Advection:
    return AdvectionDivergenceFormVector(
        TwoThirdsRule, variable=variable, velocity="velocity"
    )


def scalar_advection(mesh: Mesh) -> Advection:
    return AdvectionDivergenceFormScalar(
        TwoThirdsRule, variable="scalar", velocity="velocity"
    )


def contribution(
    mesh: Mesh, equation: Equation, state: Mapping[str, torch.Tensor]
) -> torch.Tensor:
    symbols = State(mesh, state)
    (term,) = equation.terms
    expression = equation.contribution(term, symbols, symbols["time"])
    return evaluate(expression, mesh, symbols.populate(state, 0.0))


def assert_close(actual: torch.Tensor, expected: torch.Tensor) -> None:
    scale = max(expected.abs().max().item(), 1.0)
    assert (actual - expected).abs().max().item() <= TOLERANCE * scale


@pytest.mark.parametrize("dimension", DIMENSIONS)
@pytest.mark.quick
def test_advection_conserves_energy(dimension: int) -> None:
    mesh = make_mesh(dimension)
    equation = Equation("velocity", [advection(mesh)], projection=Project)
    u_spectral = velocity_spectral(mesh)

    a_spectral = contribution(mesh, equation, {"velocity": u_spectral})

    rate = inner_product(mesh, u_spectral, a_spectral)
    assert norm(mesh, a_spectral) > 0.1
    assert abs(rate) <= TOLERANCE * norm(mesh, u_spectral) * norm(mesh, a_spectral)


def test_projected_advection_is_divergence_free() -> None:
    dimension = 3
    mesh = make_mesh(dimension)
    equation = Equation("velocity", [advection(mesh)], projection=Project)

    a_spectral = contribution(mesh, equation, {"velocity": velocity_spectral(mesh)})

    divergence_spectral = evaluate(Divergence(Capture("advection", a_spectral)), mesh)
    assert_close(divergence_spectral, torch.zeros(()))


def test_advection_of_a_shear_by_a_uniform_flow() -> None:
    dimension = 3
    mesh = make_mesh(dimension)
    x = mesh.coordinates()[0]
    u_physical = torch.zeros(dimension, *mesh.physical_shape, dtype=mesh.dtype)
    u_physical[0] = 0.7
    u_physical[-1] = 1.3 * torch.sin(x)
    state = {"velocity": mesh.decomposition.to_spectral(u_physical)}

    equation = Equation("velocity", [advection(mesh)])

    a_spectral = contribution(mesh, equation, state)

    expected_physical = torch.zeros_like(u_physical)
    expected_physical[-1] = -0.7 * 1.3 * torch.cos(x)
    expected_spectral = mesh.decomposition.to_spectral(expected_physical)
    assert_close(a_spectral, expected_spectral)


def test_advection_of_a_scalar_by_a_uniform_flow() -> None:
    dimension = 3
    mesh = make_mesh(dimension)
    y = mesh.coordinates()[1]
    u_physical = torch.zeros(dimension, *mesh.physical_shape, dtype=mesh.dtype)
    u_physical[1] = 0.6
    state = {
        "velocity": mesh.decomposition.to_spectral(u_physical),
        "scalar": mesh.decomposition.to_spectral(torch.sin(2 * y)),
    }
    equation = Equation("scalar", [scalar_advection(mesh)])

    a_spectral = contribution(mesh, equation, state)

    expected_spectral = mesh.decomposition.to_spectral(-0.6 * 2 * torch.cos(2 * y))
    assert_close(a_spectral, expected_spectral)


def test_advection_of_a_scalar_conserves_its_variance() -> None:
    dimension = 3
    mesh = make_mesh(dimension)
    scalar_spectral = band_limited_spectral(mesh, seed=1)
    state = {"velocity": velocity_spectral(mesh), "scalar": scalar_spectral}
    equation = Equation("scalar", [scalar_advection(mesh)])

    a_spectral = contribution(mesh, equation, state)

    rate = inner_product(mesh, scalar_spectral, a_spectral)
    assert norm(mesh, a_spectral) > 0.1
    assert abs(rate) <= TOLERANCE * norm(mesh, scalar_spectral) * norm(mesh, a_spectral)


@pytest.mark.quick
def test_rotational_form_matches_divergence_form_once_projected() -> None:
    dimension = 3
    mesh = make_mesh(dimension)
    state = {"velocity": velocity_spectral(mesh)}
    divergence_form = Equation("velocity", [advection(mesh)], projection=Project)
    rotational_form = Equation(
        "velocity",
        [
            AdvectionRotationalFormVector(
                TwoThirdsRule, variable="velocity", velocity="velocity"
            )
        ],
        projection=Project,
    )

    expected_spectral = contribution(mesh, divergence_form, state)
    a_spectral = contribution(mesh, rotational_form, state)

    assert norm(mesh, expected_spectral) > 0.1
    assert_close(a_spectral, expected_spectral)
