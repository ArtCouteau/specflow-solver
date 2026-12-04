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


@pytest.mark.parametrize("index", [0, 5])
def test_the_z_slice_is_the_plane_at_an_index_of_the_last_axis(index: int) -> None:
    mesh = make_mesh(3)
    field_physical = random_physical(mesh, 3)

    plane_physical = operators.z_slice(mesh, field_physical, index=index)

    assert torch.equal(plane_physical, field_physical[..., index])
