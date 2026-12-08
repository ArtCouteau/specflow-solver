import math

import pytest
import torch

from specflow.graph.expressions import Expression, Input
from specflow.graph.plan import evaluate
from specflow.mesh import Mesh
from specflow.numerics.operations import (
    Curl3D,
    Gradient,
    Project,
)

DIMENSIONS = [1, 2, 3]
TOLERANCE = 1e-12
FIELD = Input("field")


def make_mesh(
    points: int,
    dimension: int,
    length: float = 2 * math.pi,
    dtype: torch.dtype = torch.float64,
) -> Mesh:
    return Mesh(points, length, dimension, dtype=dtype)


def mode(mesh: Mesh, integers: tuple[int, ...]) -> torch.Tensor:
    shape = (mesh.dimension,) + mesh.dimension * (1,)
    wavevector = torch.tensor(integers, dtype=mesh.dtype).reshape(shape)
    return (2 * math.pi / mesh.length) * wavevector


def phase(mesh: Mesh, integers: tuple[int, ...]) -> torch.Tensor:
    return (mode(mesh, integers) * mesh.coordinates).sum(0)


def spectral(mesh: Mesh, field_physical: torch.Tensor) -> torch.Tensor:
    return mesh.decomposition.to_spectral(field_physical)


def physical(mesh: Mesh, field_spectral: torch.Tensor) -> torch.Tensor:
    return mesh.decomposition.to_physical(field_spectral)


def evaluated(
    expression: Expression, mesh: Mesh, field_spectral: torch.Tensor
) -> torch.Tensor:
    return evaluate(expression, mesh, field=field_spectral)


def random_vector_spectral(mesh: Mesh, *leading: int, seed: int = 0) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    shape = (*leading, mesh.dimension, *mesh.physical_shape)
    field_physical = torch.randn(shape, generator=generator, dtype=mesh.dtype)
    return spectral(mesh, field_physical)


MODES = {1: (3,), 2: (1, -2), 3: (2, -1, 3)}


@pytest.mark.parametrize("dimension", DIMENSIONS)
def test_gradient_of_a_single_mode(dimension: int) -> None:
    mesh = make_mesh(16, dimension, length=0.7)
    integers = MODES[dimension]
    scalar_physical = torch.cos(phase(mesh, integers)).expand(2, *mesh.physical_shape)
    gradient_spectral = evaluated(
        Gradient(FIELD), mesh, spectral(mesh, scalar_physical)
    )
    assert gradient_spectral.shape == (2, dimension, *mesh.spectral_shape)
    expected = -mode(mesh, integers) * torch.sin(phase(mesh, integers))
    torch.testing.assert_close(
        physical(mesh, gradient_spectral), expected.expand(2, *expected.shape)
    )


@pytest.mark.parametrize("dimension", [2, 3])
def test_projection_removes_gradients(dimension: int) -> None:
    mesh = make_mesh(8, dimension, length=1.0)
    potential_spectral = random_vector_spectral(mesh)[0]
    gradient_spectral = evaluated(Gradient(FIELD), mesh, potential_spectral)
    scale = gradient_spectral.abs().max().item()
    projected_spectral = evaluated(Project(FIELD), mesh, gradient_spectral)
    assert projected_spectral.abs().max().item() <= TOLERANCE * scale


def test_projection_preserves_a_divergence_free_field_in_2d() -> None:
    mesh = make_mesh(16, 2)
    x, y = mesh.coordinates
    velocity_physical = torch.stack(
        [torch.sin(x) * torch.cos(3 * y), -torch.cos(x) * torch.sin(3 * y) / 3]
    )
    velocity_spectral = spectral(mesh, velocity_physical)
    torch.testing.assert_close(
        evaluated(Project(FIELD), mesh, velocity_spectral), velocity_spectral
    )


def test_projection_preserves_a_curl_in_3d() -> None:
    mesh = make_mesh(8, 3)
    velocity_spectral = evaluated(Curl3D(FIELD), mesh, random_vector_spectral(mesh, 2))
    torch.testing.assert_close(
        evaluated(Project(FIELD), mesh, velocity_spectral), velocity_spectral
    )
