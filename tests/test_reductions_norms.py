import math

import pytest
import torch

from specflow.graph.expressions import Input
from specflow.graph.plan import evaluate
from specflow.mesh import Mesh
from specflow.numerics.norms import RmsScalar
from specflow.numerics.reductions import ParsevalSum, VolumeAverage

POINTS = 8


def make_mesh(dimension: int) -> Mesh:
    return Mesh(POINTS, 2 * math.pi, dimension)


def random_physical(mesh: Mesh, *shape: int, seed: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    full_shape = (*shape, *mesh.physical_shape)
    return torch.randn(full_shape, generator=generator, dtype=mesh.dtype)


def volume_average(mesh: Mesh, field_physical: torch.Tensor) -> torch.Tensor:
    return evaluate(VolumeAverage(Input("field")), mesh, field=field_physical)


def parseval_sum(mesh: Mesh, field_spectral: torch.Tensor) -> torch.Tensor:
    return evaluate(ParsevalSum(Input("field")), mesh, field=field_spectral)


def test_the_volume_average_of_a_product_is_the_parseval_sum_of_its_values() -> None:
    dimension = 3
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


def test_the_rms_of_a_sine_is_one_over_root_two() -> None:
    mesh = make_mesh(2)
    field_physical = torch.sin(mesh.coordinates[0])

    rms = evaluate(
        RmsScalar(Input("field")),
        mesh,
        field=mesh.decomposition.to_spectral(field_physical),
    )

    assert rms.item() == pytest.approx(1 / math.sqrt(2), rel=1e-14)
