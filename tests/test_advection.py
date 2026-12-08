import math
from collections.abc import Mapping

import pytest
import torch

from specflow.equation import Equation
from specflow.graph.expressions import Input
from specflow.graph.plan import evaluate
from specflow.mesh import Mesh
from specflow.numerics.dealiasing import TwoThirdsDealiasing
from specflow.numerics.operations import Divergence, Project
from specflow.terms import (
    Advection,
    AdvectionDivergenceFormScalar,
    AdvectionDivergenceFormVector,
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
    projected_spectral = evaluate(Project(Input("field")), mesh, field=field_spectral)
    return projected_spectral.div_(norm(mesh, projected_spectral))


def inner_product(
    mesh: Mesh, a_spectral: torch.Tensor, b_spectral: torch.Tensor
) -> float:
    products = (a_spectral.conj() * b_spectral).real * mesh.parseval_weights
    return mesh.decomposition.sum(products).sum().item()


def norm(mesh: Mesh, field_spectral: torch.Tensor) -> float:
    return math.sqrt(inner_product(mesh, field_spectral, field_spectral))


def advection(mesh: Mesh, variable: str = "velocity") -> Advection:
    dealiasing = TwoThirdsDealiasing(mesh)
    return AdvectionDivergenceFormVector(
        dealiasing, variable=variable, velocity="velocity"
    )


def scalar_advection(mesh: Mesh) -> Advection:
    dealiasing = TwoThirdsDealiasing(mesh)
    return AdvectionDivergenceFormScalar(
        dealiasing, variable="scalar", velocity="velocity"
    )


def contribution(
    mesh: Mesh, equation: Equation, state: Mapping[str, torch.Tensor]
) -> torch.Tensor:
    inputs = {name: Input(name) for name in state}
    (term,) = equation.terms
    return evaluate(equation.contribution(term, inputs, Input("time")), mesh, **state)


def assert_close(actual: torch.Tensor, expected: torch.Tensor) -> None:
    scale = max(expected.abs().max().item(), 1.0)
    assert (actual - expected).abs().max().item() <= TOLERANCE * scale


@pytest.mark.parametrize("dimension", DIMENSIONS)
def test_advection_conserves_energy(dimension: int) -> None:
    mesh = make_mesh(dimension)
    equation = Equation("velocity", [advection(mesh)], projection=Project)
    u_spectral = velocity_spectral(mesh)

    a_spectral = contribution(mesh, equation, {"velocity": u_spectral})

    rate = inner_product(mesh, u_spectral, a_spectral)
    assert norm(mesh, a_spectral) > 0.1
    assert abs(rate) <= TOLERANCE * norm(mesh, u_spectral) * norm(mesh, a_spectral)


@pytest.mark.parametrize("dimension", DIMENSIONS)
def test_projected_advection_is_divergence_free(dimension: int) -> None:
    mesh = make_mesh(dimension)
    equation = Equation("velocity", [advection(mesh)], projection=Project)

    a_spectral = contribution(mesh, equation, {"velocity": velocity_spectral(mesh)})

    divergence_spectral = evaluate(
        Divergence(Input("advection")), mesh, advection=a_spectral
    )
    assert_close(divergence_spectral, torch.zeros(()))


@pytest.mark.parametrize("dimension", DIMENSIONS)
def test_advection_of_a_shear_by_a_uniform_flow(dimension: int) -> None:
    mesh = make_mesh(dimension)
    x = mesh.coordinates[0]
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


@pytest.mark.parametrize("dimension", DIMENSIONS)
def test_advection_of_a_vector_by_a_uniform_flow(dimension: int) -> None:
    mesh = make_mesh(dimension)
    y = mesh.coordinates[1]
    u_physical = torch.zeros(dimension, *mesh.physical_shape, dtype=mesh.dtype)
    u_physical[1] = 0.6
    q_physical = torch.zeros_like(u_physical)
    q_physical[0] = torch.sin(2 * y)
    q_physical[-1] = 0.4 * torch.cos(y)
    state = {
        "velocity": mesh.decomposition.to_spectral(u_physical),
        "vector": mesh.decomposition.to_spectral(q_physical),
    }
    equation = Equation("vector", [advection(mesh, "vector")])

    a_spectral = contribution(mesh, equation, state)

    expected_physical = torch.zeros_like(q_physical)
    expected_physical[0] = -0.6 * 2 * torch.cos(2 * y)
    expected_physical[-1] = 0.6 * 0.4 * torch.sin(y)
    expected_spectral = mesh.decomposition.to_spectral(expected_physical)
    assert_close(a_spectral, expected_spectral)


@pytest.mark.parametrize("dimension", DIMENSIONS)
def test_advection_of_a_scalar_by_a_uniform_flow(dimension: int) -> None:
    mesh = make_mesh(dimension)
    y = mesh.coordinates[1]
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


@pytest.mark.parametrize("dimension", DIMENSIONS)
def test_advection_of_a_scalar_conserves_its_variance(dimension: int) -> None:
    mesh = make_mesh(dimension)
    scalar_spectral = band_limited_spectral(mesh, seed=1)
    state = {"velocity": velocity_spectral(mesh), "scalar": scalar_spectral}
    equation = Equation("scalar", [scalar_advection(mesh)])

    a_spectral = contribution(mesh, equation, state)

    rate = inner_product(mesh, scalar_spectral, a_spectral)
    assert norm(mesh, a_spectral) > 0.1
    assert abs(rate) <= TOLERANCE * norm(mesh, scalar_spectral) * norm(mesh, a_spectral)
