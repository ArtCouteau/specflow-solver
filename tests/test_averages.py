import math

import pytest
import torch

from specflow.graph.expressions import Expression, Input
from specflow.graph.plan import evaluate
from specflow.mesh import Mesh
from specflow.numerics.averages import (
    ParsevalSum,
    RelativeErrorScalar,
    RelativeErrorVector,
    RmsScalar,
    RmsVector,
    VolumeAverage,
)

POINTS = 8


def make_mesh(dimension: int) -> Mesh:
    return Mesh(POINTS, 2 * math.pi, dimension)


def random_physical(mesh: Mesh, *shape: int, seed: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    full_shape = (*shape, *mesh.physical_shape)
    return torch.randn(full_shape, generator=generator, dtype=mesh.dtype)


def mean_over_points(mesh: Mesh, field_physical: torch.Tensor) -> torch.Tensor:
    return field_physical.mean(dim=tuple(range(-mesh.dimension, 0)))


def volume_average(mesh: Mesh, field_physical: torch.Tensor) -> torch.Tensor:
    return evaluate(VolumeAverage(Input("field")), mesh, field=field_physical)


def parseval_sum(mesh: Mesh, field_spectral: torch.Tensor) -> torch.Tensor:
    return evaluate(ParsevalSum(Input("field")), mesh, field=field_spectral)


@pytest.mark.parametrize("dimension", [1, 2, 3])
def test_the_volume_average_is_the_mean_at_the_mesh_points(dimension: int) -> None:
    mesh = make_mesh(dimension)
    field_physical = random_physical(mesh, 3, dimension, seed=0)

    average = volume_average(mesh, field_physical)

    assert average.shape == (3, dimension)
    expected = mean_over_points(mesh, field_physical)
    torch.testing.assert_close(average, expected, rtol=1e-13, atol=1e-15)


@pytest.mark.parametrize("dimension", [1, 2, 3])
def test_the_volume_average_of_a_product_is_the_parseval_sum_of_its_values(
    dimension: int,
) -> None:
    mesh = make_mesh(dimension)
    first_physical = random_physical(mesh, 3, dimension, seed=2)
    second_physical = random_physical(mesh, 3, dimension, seed=3)
    first_spectral = mesh.decomposition.to_spectral(first_physical)
    second_spectral = mesh.decomposition.to_spectral(second_physical)

    product_spectral = (first_spectral.conj() * second_spectral).real.sum(dim=1)
    parseval = parseval_sum(mesh, product_spectral)

    product_physical = (first_physical * second_physical).sum(dim=1)
    expected = volume_average(mesh, product_physical)
    assert parseval.shape == (3,)
    torch.testing.assert_close(parseval, expected, rtol=1e-13, atol=1e-14)


@pytest.mark.parametrize("dimension", [1, 2, 3])
def test_the_parseval_sum_of_the_squares_is_the_mean_square(dimension: int) -> None:
    mesh = make_mesh(dimension)
    field_physical = random_physical(mesh, seed=1)
    field_spectral = mesh.decomposition.to_spectral(field_physical)

    parseval = parseval_sum(mesh, field_spectral.abs().square())

    expected = volume_average(mesh, field_physical.square())
    torch.testing.assert_close(parseval, expected, rtol=1e-13, atol=1e-15)


def test_the_parseval_sum_weights_each_wavenumber_by_its_value() -> None:
    mesh = make_mesh(2)
    x, y = mesh.coordinates[0], mesh.coordinates[1]
    field_spectral = mesh.decomposition.to_spectral(
        torch.cos(x) + 0.5 * torch.sin(2 * y)
    )

    parseval = parseval_sum(
        mesh, field_spectral.abs().square() * mesh.wavenumbers_squared
    )

    assert parseval.item() == pytest.approx(0.5 + 4 * 0.125, rel=1e-14)


def test_the_rms_of_a_sine_is_one_over_root_two() -> None:
    mesh = make_mesh(2)
    field_physical = torch.sin(mesh.coordinates[0])

    rms = evaluate(
        RmsScalar(Input("field")),
        mesh,
        field=mesh.decomposition.to_spectral(field_physical),
    )

    assert rms.item() == pytest.approx(1 / math.sqrt(2), rel=1e-14)


def test_the_rms_of_a_unit_vector_field_is_one() -> None:
    mesh = make_mesh(2)
    x = mesh.coordinates[0]
    field_physical = torch.stack([torch.sin(x), torch.cos(x)])

    rms = evaluate(
        RmsVector(Input("field")),
        mesh,
        field=mesh.decomposition.to_spectral(field_physical),
    )

    assert rms.item() == pytest.approx(1.0, rel=1e-14)


RELATIVE_ERRORS = {"scalar": RelativeErrorScalar, "vector": RelativeErrorVector}


@pytest.mark.parametrize("order", RELATIVE_ERRORS)
def test_the_relative_error_of_a_scaled_field_is_the_scale_minus_one(
    order: str,
) -> None:
    mesh = make_mesh(2)
    shape = (2,) if order == "vector" else ()
    reference_spectral = mesh.decomposition.to_spectral(
        random_physical(mesh, *shape, seed=5)
    )
    error: Expression = RELATIVE_ERRORS[order](Input("field"), Input("reference"))

    value = evaluate(
        error, mesh, field=1.1 * reference_spectral, reference=reference_spectral
    )

    assert value.shape == ()
    assert value.item() == pytest.approx(0.1, rel=1e-12)
