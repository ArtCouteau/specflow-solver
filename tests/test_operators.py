import math

import pytest
import torch

from specflow.decomposition import SerialDecomposition
from specflow.mesh import Mesh
from specflow.processing import operators

POINTS = 8


def make_mesh(dimension: int) -> Mesh:
    return Mesh(POINTS, 2 * math.pi, dimension, SerialDecomposition(POINTS, dimension))


def random_physical(mesh: Mesh, *leading: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(0)
    shape = (*leading, *mesh.physical_shape)
    return torch.randn(shape, generator=generator, dtype=mesh.dtype)


def random_vector_spectral(mesh: Mesh) -> torch.Tensor:
    velocity_physical = random_physical(mesh, mesh.dimension)
    return mesh.decomposition.to_spectral(velocity_physical)


@pytest.mark.parametrize("dimension", [1, 2, 3])
def test_the_transforms_are_those_of_the_decomposition(dimension: int) -> None:
    mesh = make_mesh(dimension)
    field_physical = random_physical(mesh, 2)
    field_spectral = mesh.decomposition.to_spectral(field_physical)

    assert torch.equal(operators.to_spectral(mesh, field_physical), field_spectral)
    assert torch.equal(
        operators.to_physical(mesh, field_spectral),
        mesh.decomposition.to_physical(field_spectral),
    )


@pytest.mark.parametrize("dimension", [1, 2, 3])
def test_the_derivatives_are_those_of_the_mesh(dimension: int) -> None:
    mesh = make_mesh(dimension)
    velocity_spectral = random_vector_spectral(mesh)

    assert torch.equal(
        operators.gradient(mesh, velocity_spectral), mesh.gradient(velocity_spectral)
    )
    assert torch.equal(
        operators.divergence(mesh, velocity_spectral),
        mesh.divergence(velocity_spectral),
    )


def test_the_curl_is_a_scalar_in_2d() -> None:
    mesh = make_mesh(2)
    velocity_spectral = random_vector_spectral(mesh)

    curl_spectral = operators.curl(mesh, velocity_spectral)

    assert torch.equal(curl_spectral, mesh.curl_2d(velocity_spectral))
    assert curl_spectral.shape == mesh.spectral_shape


def test_the_curl_is_a_vector_in_3d() -> None:
    mesh = make_mesh(3)
    velocity_spectral = random_vector_spectral(mesh)

    curl_spectral = operators.curl(mesh, velocity_spectral)

    assert torch.equal(curl_spectral, mesh.curl_3d(velocity_spectral))
    assert curl_spectral.shape == (3, *mesh.spectral_shape)


def test_the_curl_of_a_1d_mesh_raises() -> None:
    mesh = make_mesh(1)

    with pytest.raises(ValueError, match="1D"):
        operators.curl(mesh, random_vector_spectral(mesh))


@pytest.mark.parametrize("index", [0, 5])
def test_the_z_slice_is_the_plane_at_an_index_of_the_last_axis(index: int) -> None:
    mesh = make_mesh(3)
    field_physical = random_physical(mesh, 3)

    plane_physical = operators.z_slice(mesh, field_physical, index=index)

    assert torch.equal(plane_physical, field_physical[..., index])


def test_the_z_slice_takes_the_first_plane_by_default() -> None:
    mesh = make_mesh(3)
    field_physical = random_physical(mesh)

    plane_physical = operators.z_slice(mesh, field_physical)

    assert torch.equal(plane_physical, field_physical[..., 0])


def test_the_z_slice_is_a_copy_that_holds_only_its_plane() -> None:
    mesh = make_mesh(3)
    field_physical = random_physical(mesh, 3)
    original_physical = field_physical.clone()

    plane_physical = operators.z_slice(mesh, field_physical, index=2)
    plane_physical.zero_()

    assert torch.equal(field_physical, original_physical)
    storage_bytes = plane_physical.untyped_storage().nbytes()
    assert storage_bytes == plane_physical.numel() * plane_physical.element_size()
