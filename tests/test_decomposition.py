import math
from typing import override

import pytest
import torch

from specflow.decomposition import Decomposition, SerialDecomposition
from specflow.mesh import Mesh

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


@pytest.mark.parametrize("dimension", DIMENSIONS)
def test_spectral_and_physical_shapes_follow_the_slices(dimension: int) -> None:
    mesh = make_mesh(8, dimension)
    field_spectral = mesh.decomposition.to_spectral(random_physical(mesh, 4))
    field_physical = mesh.decomposition.to_physical(field_spectral)
    decomposition = mesh.decomposition
    spectral_lengths = tuple(s.stop - s.start for s in decomposition.spectral_slices)
    physical_lengths = tuple(s.stop - s.start for s in decomposition.physical_slices)
    assert spectral_lengths == (dimension - 1) * (8,) + (5,)
    assert physical_lengths == dimension * (8,)
    assert field_spectral.shape == (4, *spectral_lengths)
    assert field_physical.shape == (4, *physical_lengths)
    assert field_spectral.dtype == torch.complex128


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


def test_to_physical_keeps_the_nyquist_mode_with_explicit_sizes() -> None:
    mesh = make_mesh(8, 1)
    field_spectral = torch.zeros(5, dtype=torch.complex128)
    field_spectral[4] = 1.0
    field_physical = mesh.decomposition.to_physical(field_spectral)
    expected = torch.tensor([1.0, -1.0] * 4, dtype=torch.float64)
    torch.testing.assert_close(field_physical, expected, rtol=0, atol=1e-14)


@pytest.mark.parametrize("dimension", DIMENSIONS)
def test_sum_and_max_reduce_the_spatial_axes_only(dimension: int) -> None:
    mesh = make_mesh(4, dimension)
    field_physical = random_physical(mesh, 2, 3)
    spatial_axes = tuple(range(-dimension, 0))
    total = mesh.decomposition.sum(field_physical)
    largest = mesh.decomposition.max(field_physical)
    assert total.shape == (2, 3)
    assert largest.shape == (2, 3)
    assert total.device == field_physical.device
    assert largest.device == field_physical.device
    torch.testing.assert_close(total, field_physical.sum(spatial_axes))
    torch.testing.assert_close(largest, field_physical.amax(spatial_axes))


def test_serial_rank_and_world_size() -> None:
    decomposition = make_mesh(4, 3).decomposition
    assert decomposition.rank == 0
    assert decomposition.world_size == 1


@pytest.mark.parametrize("dimension", DIMENSIONS)
def test_gather_then_scatter_returns_the_local_field(dimension: int) -> None:
    mesh = make_mesh(8, dimension)
    field_spectral = mesh.decomposition.to_spectral(random_physical(mesh, 3))
    gathered = mesh.decomposition.gather(field_spectral)
    assert gathered.shape == (3, *((dimension - 1) * (8,) + (5,)))
    torch.testing.assert_close(mesh.decomposition.scatter(gathered), field_spectral)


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
def test_binned_sum_keeps_the_leading_axes_device_and_dtype(dimension: int) -> None:
    mesh = make_mesh(4, dimension)
    field_physical = random_physical(mesh, 2, 3)
    binned = mesh.decomposition.binned_sum(field_physical, random_bins(mesh, 5), 5)
    assert binned.shape == (2, 3, 5)
    assert binned.dtype == field_physical.dtype
    assert binned.device == field_physical.device


@pytest.mark.parametrize("dimension", DIMENSIONS)
def test_binned_sum_matches_the_sum_over_each_bin(dimension: int) -> None:
    mesh = make_mesh(4, dimension)
    field_physical = random_physical(mesh, 3)
    bins = random_bins(mesh, 4)
    binned = mesh.decomposition.binned_sum(field_physical, bins, 4)
    for b in range(4):
        expected = mesh.decomposition.sum(field_physical * (bins == b))
        torch.testing.assert_close(binned[..., b], expected, rtol=0, atol=1e-13)


def test_binned_sum_leaves_an_empty_bin_at_zero() -> None:
    mesh = make_mesh(4, 2)
    field_physical = random_physical(mesh, 2)
    bins = torch.zeros(4, 4, dtype=torch.int64)
    bins[1:] = 2
    binned = mesh.decomposition.binned_sum(field_physical, bins, 4)
    assert torch.equal(binned[:, 1], torch.zeros(2, dtype=torch.float64))
    assert torch.equal(binned[:, 3], torch.zeros(2, dtype=torch.float64))


def test_binned_sum_counts_integer_values() -> None:
    mesh = make_mesh(4, 3)
    bins = random_bins(mesh, 6, 3)
    ones = torch.ones(3, 4, 4, 4, dtype=torch.int64)
    counts = mesh.decomposition.binned_sum(ones, bins, 6)
    assert counts.dtype == torch.int64
    assert torch.equal(counts.sum(-1), torch.full((3,), 64))


class RankOnlyDecomposition(Decomposition):
    @property
    @override
    def rank(self) -> int:
        return 0


def build(decomposition_class: type[Decomposition]) -> Decomposition:
    return decomposition_class()


def test_a_decomposition_missing_an_abstract_method_raises_at_instantiation() -> None:
    with pytest.raises(TypeError, match="abstract"):
        build(RankOnlyDecomposition)
