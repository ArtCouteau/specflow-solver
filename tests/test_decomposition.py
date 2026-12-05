import math

import pytest
import torch

from specflow.mesh import Mesh
from specflow.numerics.decomposition import SerialDecomposition

DIMENSIONS = [1, 2, 3]


def make_mesh(points: int, dimension: int, length: float = 2 * math.pi) -> Mesh:
    return Mesh(points, length, dimension, SerialDecomposition(points, dimension))


def random_physical(mesh: Mesh, *leading: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(0)
    shape = (*leading, *(mesh.dimension * (mesh.points,)))
    return torch.randn(shape, generator=generator, dtype=torch.float64)


@pytest.mark.parametrize("dimension", DIMENSIONS)
def test_round_trip_from_physical_space_is_exact(dimension: int) -> None:
    mesh = make_mesh(8, dimension)
    field_physical = random_physical(mesh, 2, 3)
    decomposition = mesh.decomposition
    round_trip = decomposition.to_physical(decomposition.to_spectral(field_physical))
    torch.testing.assert_close(round_trip, field_physical, rtol=0, atol=1e-14)


def test_forward_normalization_gives_fourier_coefficients() -> None:
    mesh = make_mesh(16, 2, length=1.0)
    x, y = torch.meshgrid(
        torch.arange(16, dtype=torch.float64) / 16,
        torch.arange(16, dtype=torch.float64) / 16,
        indexing="ij",
    )
    field_physical = 3.0 + 2.0 * torch.cos(2 * math.pi * (x + 2 * y))
    field_spectral = mesh.decomposition.to_spectral(field_physical)
    expected = torch.zeros(16, 9, dtype=torch.complex128)
    expected[0, 0] = 3.0
    expected[1, 2] = 1.0
    torch.testing.assert_close(field_spectral, expected, rtol=0, atol=1e-14)


def random_bins(mesh: Mesh, count: int, *leading: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(1)
    shape = (*leading, *(mesh.dimension * (mesh.points,)))
    return torch.randint(count, shape, generator=generator)


@pytest.mark.parametrize("dimension", DIMENSIONS)
def test_binned_sum_totals_the_plain_sum(dimension: int) -> None:
    mesh = make_mesh(4, dimension)
    field_physical = random_physical(mesh, 2, 3)
    bins = random_bins(mesh, 5, 2, 3)
    binned = mesh.decomposition.binned_sum(field_physical, bins, 5)
    torch.testing.assert_close(
        binned.sum(-1), mesh.decomposition.sum(field_physical), rtol=0, atol=1e-13
    )


@pytest.mark.parametrize("dimension", DIMENSIONS)
def test_binned_sum_matches_the_sum_over_each_bin(dimension: int) -> None:
    mesh = make_mesh(4, dimension)
    field_physical = random_physical(mesh, 3)
    bins = random_bins(mesh, 4)
    binned = mesh.decomposition.binned_sum(field_physical, bins, 4)
    for b in range(4):
        expected = mesh.decomposition.sum(field_physical * (bins == b))
        torch.testing.assert_close(binned[..., b], expected, rtol=0, atol=1e-13)
