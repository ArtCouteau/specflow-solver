import math

import pytest
import torch

from specflow.decomposition import SerialDecomposition
from specflow.mesh import Mesh
from specflow.processing import averages

POINTS = 8


def make_mesh(dimension: int) -> Mesh:
    return Mesh(POINTS, 2 * math.pi, dimension, SerialDecomposition(POINTS, dimension))


def random_physical(mesh: Mesh, *shape: int, seed: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    full_shape = (*shape, *mesh.physical_shape)
    return torch.randn(full_shape, generator=generator, dtype=mesh.dtype)


def mean_over_points(mesh: Mesh, field_physical: torch.Tensor) -> torch.Tensor:
    return field_physical.mean(dim=tuple(range(-mesh.dimension, 0)))


@pytest.mark.parametrize("dimension", [1, 2, 3])
def test_the_mean_square_of_a_scalar_is_the_mean_at_the_mesh_points(
    dimension: int,
) -> None:
    mesh = make_mesh(dimension)
    field_physical = random_physical(mesh, seed=0)

    mean_square = averages.mean_square(
        mesh, mesh.decomposition.to_spectral(field_physical)
    )

    expected = mean_over_points(mesh, field_physical.square())
    torch.testing.assert_close(mean_square, expected, rtol=1e-13, atol=1e-15)


def test_the_mean_square_of_a_vector_sums_its_components() -> None:
    mesh = make_mesh(2)
    field_physical = random_physical(mesh, 2, seed=1)

    mean_square = averages.mean_square(
        mesh, mesh.decomposition.to_spectral(field_physical), 1
    )

    expected = mean_over_points(mesh, field_physical.square().sum(dim=0))
    torch.testing.assert_close(mean_square, expected, rtol=1e-13, atol=1e-15)


def test_the_mean_square_with_a_multiplier_weights_each_wavenumber() -> None:
    mesh = make_mesh(2)
    x, y = mesh.coordinates[0], mesh.coordinates[1]
    field_physical = torch.cos(x) + 0.5 * torch.sin(2 * y)

    mean_square = averages.mean_square(
        mesh,
        mesh.decomposition.to_spectral(field_physical),
        0,
        mesh.wavenumbers_squared,
    )

    assert mean_square.item() == pytest.approx(0.5 + 4 * 0.125, rel=1e-14)


@pytest.mark.parametrize("dimension", [1, 2, 3])
def test_the_inner_product_is_the_mean_at_the_mesh_points(dimension: int) -> None:
    mesh = make_mesh(dimension)
    first_physical = random_physical(mesh, 3, dimension, seed=2)
    second_physical = random_physical(mesh, 3, dimension, seed=3)

    inner = averages.inner(
        mesh,
        mesh.decomposition.to_spectral(first_physical),
        mesh.decomposition.to_spectral(second_physical),
        1,
    )

    product_physical = (first_physical * second_physical).sum(dim=1)
    expected = mean_over_points(mesh, product_physical)
    assert inner.shape == (3,)
    torch.testing.assert_close(inner, expected, rtol=1e-13, atol=1e-14)


def test_the_inner_product_of_a_field_with_itself_is_its_mean_square() -> None:
    mesh = make_mesh(3)
    field_spectral = mesh.decomposition.to_spectral(random_physical(mesh, 3, seed=4))

    inner = averages.inner(mesh, field_spectral, field_spectral, 1)

    expected = averages.mean_square(mesh, field_spectral, 1)
    torch.testing.assert_close(inner, expected, rtol=1e-14, atol=0.0)


def test_the_rms_of_a_sine_is_one_over_root_two() -> None:
    mesh = make_mesh(2)
    field_physical = torch.sin(mesh.coordinates[0])

    rms = averages.rms(mesh, mesh.decomposition.to_spectral(field_physical))

    assert rms.item() == pytest.approx(1 / math.sqrt(2), rel=1e-14)


@pytest.mark.parametrize("component_axes", [0, 1])
def test_the_relative_error_of_a_scaled_field_is_the_scale_minus_one(
    component_axes: int,
) -> None:
    mesh = make_mesh(2)
    shape = (2,) if component_axes else ()
    reference_spectral = mesh.decomposition.to_spectral(
        random_physical(mesh, *shape, seed=5)
    )

    error = averages.relative_error(
        mesh, 1.1 * reference_spectral, reference_spectral, component_axes
    )

    assert error.shape == ()
    assert error.item() == pytest.approx(0.1, rel=1e-12)


def test_averages_keep_the_leading_axes_on_the_device() -> None:
    mesh = make_mesh(2)
    field_physical = torch.sin(mesh.coordinates[0])
    ensemble_spectral = mesh.decomposition.to_spectral(
        torch.stack([field_physical, 2 * field_physical])
    )

    mean_square = averages.mean_square(mesh, ensemble_spectral)

    assert mean_square.shape == (2,)
    assert mean_square.dtype == mesh.dtype
    assert mean_square.device == mesh.wavenumbers.device
    assert mean_square.tolist() == pytest.approx([0.5, 2.0], rel=1e-14)
