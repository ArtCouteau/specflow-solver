import math

import pytest
import torch

from specflow.mesh import Mesh
from specflow.numerics.decomposition import SerialDecomposition

DIMENSIONS = [1, 2, 3]


def make_mesh(
    points: int,
    dimension: int,
    length: float = 2 * math.pi,
    dtype: torch.dtype = torch.float64,
    device: torch.device = torch.device("cpu"),
) -> Mesh:
    decomposition = SerialDecomposition(points, dimension)
    return Mesh(points, length, dimension, decomposition, dtype=dtype, device=device)


def test_wavenumbers_are_two_pi_over_length_times_the_integer() -> None:
    mesh = make_mesh(8, 2, length=0.5)
    n = torch.tensor([0, 1, 2, 3, -4, -3, -2, -1], dtype=torch.float64)
    n_last = torch.tensor([0, 1, 2, 3, 4], dtype=torch.float64)
    scale = 2 * math.pi / 0.5
    torch.testing.assert_close(mesh.wavenumbers[0, :, 0], scale * n)
    torch.testing.assert_close(mesh.wavenumbers[1, 0, :], scale * n_last)
    torch.testing.assert_close(
        mesh.wavenumbers_squared, mesh.wavenumbers.square().sum(0)
    )


def test_inverse_wavenumbers_squared_inverts_the_derivative_wavenumbers() -> None:
    mesh = make_mesh(8, 3)
    inverse = mesh.inverse_wavenumbers_squared
    derivative_squared = mesh.derivative_wavenumbers.square().sum(dim=0)
    nonzero = derivative_squared > 0
    assert inverse[0, 0, 0].item() == 0.0
    assert torch.all(inverse[~nonzero] == 0)
    torch.testing.assert_close(
        (inverse * derivative_squared)[nonzero], torch.ones_like(inverse)[nonzero]
    )


@pytest.mark.parametrize("dimension", DIMENSIONS)
def test_parseval_weights_give_the_mean_square(dimension: int) -> None:
    mesh = make_mesh(8, dimension)
    generator = torch.Generator().manual_seed(1)
    field_physical = torch.randn(mesh.physical_shape, generator=generator).double()
    field_spectral = mesh.decomposition.to_spectral(field_physical)
    parseval = (mesh.parseval_weights * field_spectral.abs().square()).sum()
    torch.testing.assert_close(parseval, field_physical.square().mean())


def test_coordinates_are_the_equispaced_points() -> None:
    mesh = make_mesh(4, 3, length=2.0)
    points = torch.tensor([0.0, 0.5, 1.0, 1.5], dtype=torch.float64)
    torch.testing.assert_close(mesh.coordinates[0, :, 1, 2], points)
    torch.testing.assert_close(mesh.coordinates[1, 3, :, 0], points)
    torch.testing.assert_close(mesh.coordinates[2, 0, 2, :], points)
    assert mesh.spacing == 0.5
