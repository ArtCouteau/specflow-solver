import math

import torch

from specflow.graph.expressions import Capture, Multiply
from specflow.graph.plan import evaluate
from specflow.mesh import Mesh
from specflow.numerics.dealiasing import PhaseShiftProduct, TwoThirdsProduct
from specflow.numerics.spectral import SmoothingFilter, SphericalMask

TOLERANCE = 1e-14


def make_mesh(points: int, dimension: int) -> Mesh:
    return Mesh(points, 2 * math.pi, dimension)


def cosine(mesh: Mesh, integers: tuple[int, ...]) -> torch.Tensor:
    wavevector = torch.tensor(integers, dtype=mesh.dtype)
    wavevector = wavevector.reshape(mesh.dimension, *mesh.dimension * (1,))
    cosine_physical = torch.cos((wavevector * mesh.coordinates).sum(0))
    return mesh.decomposition.to_spectral(cosine_physical)


def product(
    mesh: Mesh, a_spectral: torch.Tensor, b_spectral: torch.Tensor
) -> torch.Tensor:
    expression = TwoThirdsProduct(
        Capture("a", a_spectral), Capture("b", b_spectral), Multiply
    )
    return evaluate(expression, mesh)


def assert_close(actual: torch.Tensor, expected: torch.Tensor) -> None:
    assert (actual - expected).abs().max().item() <= TOLERANCE


def test_a_band_limited_product_below_the_cutoff_is_exact() -> None:
    mesh = make_mesh(12, 1)

    result_spectral = product(mesh, cosine(mesh, (1,)), cosine(mesh, (2,)))

    expected_spectral = (cosine(mesh, (1,)) + cosine(mesh, (3,))) / 2
    assert_close(result_spectral, expected_spectral)


def test_an_aliased_product_is_removed_exactly() -> None:
    mesh = make_mesh(10, 1)

    result_spectral = product(mesh, cosine(mesh, (3,)), cosine(mesh, (3,)))

    assert_close(result_spectral, cosine(mesh, (0,)) / 2)


def test_the_truncation_is_spherical() -> None:
    mesh = make_mesh(12, 2)

    result_spectral = product(mesh, cosine(mesh, (3, 0)), cosine(mesh, (0, 3)))
    kept_spectral = product(mesh, cosine(mesh, (3, 0)), cosine(mesh, (0, 1)))

    assert_close(result_spectral, torch.zeros(()))
    expected_spectral = (cosine(mesh, (3, 1)) + cosine(mesh, (3, -1))) / 2
    assert_close(kept_spectral, expected_spectral)


def test_the_band_of_the_two_thirds_product_is_a_third_of_the_points() -> None:
    mesh = make_mesh(12, 3)

    mask = evaluate(SphericalMask(TwoThirdsProduct.radius), mesh)

    integers = mesh.integer_wavenumbers.to(mesh.dtype)
    expected = (integers.square().sum(dim=0) < (mesh.points / 3) ** 2).to(mesh.dtype)
    assert torch.equal(mask, expected)


def band_limited(mesh: Mesh, radius: float, seed: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    field_physical = torch.randn(
        mesh.physical_shape, generator=generator, dtype=mesh.dtype
    )
    field_spectral = mesh.decomposition.to_spectral(field_physical)
    field_spectral *= evaluate(SphericalMask(radius), mesh)
    return field_spectral / field_spectral.abs().max()


def zero_padded(coarse: Mesh, fine: Mesh, field_spectral: torch.Tensor) -> torch.Tensor:
    padded_spectral = torch.zeros(fine.spectral_shape, dtype=fine.complex_dtype)
    integers = coarse.integer_wavenumbers
    indices = (*(integers[:-1] % fine.points), integers[-1])
    padded_spectral[indices] = field_spectral
    return padded_spectral


def truncated(coarse: Mesh, fine: Mesh, field_spectral: torch.Tensor) -> torch.Tensor:
    integers = coarse.integer_wavenumbers
    indices = (*(integers[:-1] % fine.points), integers[-1])
    return field_spectral[indices]


def test_phase_shifting_equals_the_zero_padded_product() -> None:
    coarse = Mesh(12, 3.0, 3)
    fine = Mesh(24, 3.0, 3)
    radius = PhaseShiftProduct.radius
    a_spectral = band_limited(coarse, radius, seed=1)
    b_spectral = band_limited(coarse, radius, seed=2)

    expression = PhaseShiftProduct(
        Capture("a", a_spectral), Capture("b", b_spectral), Multiply
    )
    result_spectral = evaluate(expression, coarse)

    product_physical = fine.decomposition.to_physical(
        zero_padded(coarse, fine, a_spectral)
    ) * fine.decomposition.to_physical(zero_padded(coarse, fine, b_spectral))
    product_spectral = fine.decomposition.to_spectral(product_physical)
    expected_spectral = truncated(coarse, fine, product_spectral)
    expected_spectral *= evaluate(SphericalMask(radius), coarse)
    assert expected_spectral.abs().max().item() > 1.0
    assert_close(result_spectral, expected_spectral)


def test_the_smoothing_filter_matches_its_closed_form() -> None:
    mesh = make_mesh(12, 3)
    strength, order = 36.0, 8.0

    smoothing = evaluate(SmoothingFilter(strength, order), mesh)

    integers = mesh.integer_wavenumbers.to(mesh.dtype)
    magnitudes = integers.square().sum(dim=0).sqrt()
    expected = torch.exp(-strength * (magnitudes / (mesh.points / 2)) ** order)
    assert_close(smoothing, expected)
