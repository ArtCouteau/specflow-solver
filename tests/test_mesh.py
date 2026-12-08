import math

import torch

from specflow.mesh import Mesh


def make_mesh(
    points: int,
    dimension: int,
    length: float = 2 * math.pi,
    dtype: torch.dtype = torch.float64,
    device: torch.device = torch.device("cpu"),
) -> Mesh:
    return Mesh(points, length, dimension, dtype=dtype, device=device)


def test_wavenumbers_are_two_pi_over_length_times_the_integer() -> None:
    mesh = make_mesh(8, 2, length=0.5)
    n = torch.tensor([0, 1, 2, 3, -4, -3, -2, -1])
    n_last = torch.tensor([0, 1, 2, 3, 4])
    scale = 2 * math.pi / 0.5
    assert torch.equal(mesh.integer_wavenumbers[0, :, 0], n)
    assert torch.equal(mesh.integer_wavenumbers[1, 0, :], n_last)
    torch.testing.assert_close(mesh.wavenumbers[0, :, 0], scale * n.double())
    torch.testing.assert_close(mesh.wavenumbers[1, 0, :], scale * n_last.double())
    torch.testing.assert_close(
        mesh.wavenumbers_squared, mesh.wavenumbers.square().sum(0)
    )
