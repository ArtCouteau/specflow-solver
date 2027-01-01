"""The mesh, the velocities and the round-off comparison the tests share."""

import math

import torch

from specflow.graph.expressions import Capture
from specflow.graph.plan import evaluate
from specflow.mesh import Mesh
from specflow.numerics.spectral import Project
from specflow.physics import flows


def make_mesh(points: int, dimension: int, length: float = 2 * math.pi) -> Mesh:
    """Return a float64 mesh on the CPU."""
    return Mesh(points, length, dimension)


def random_velocity_spectral(mesh: Mesh, *leading: int, seed: int = 0) -> torch.Tensor:
    """Return a solenoidal velocity of white noise in the band $|n| < N / 3$."""
    generator = torch.Generator().manual_seed(seed)
    shape = (*leading, mesh.dimension, *mesh.physical_shape)
    field_physical = torch.randn(shape, generator=generator, dtype=mesh.dtype)
    field_spectral = mesh.decomposition.to_spectral(field_physical)
    field_spectral.mul_(mesh.integer_wavenumbers_squared < (mesh.points / 3) ** 2)
    return evaluate(Project(Capture("field", field_spectral)), mesh)


def taylor_green_spectral(mesh: Mesh) -> torch.Tensor:
    """Return the initial Taylor-Green vortex in the dimension of the mesh."""
    if mesh.dimension == 2:
        velocity_physical = flows.taylor_green_2d_physical(mesh, viscosity=0, time=0)
    else:
        velocity_physical = flows.taylor_green_3d_physical(mesh)
    return mesh.decomposition.to_spectral(velocity_physical)


def assert_round_off(
    actual: torch.Tensor, expected: torch.Tensor, *, tolerance: float
) -> None:
    """Compare within ``tolerance`` times the largest expected magnitude, at least 1."""
    scale = max(expected.abs().max().item(), 1.0)
    assert math.isfinite(scale)
    torch.testing.assert_close(actual, expected, rtol=0, atol=tolerance * scale)
