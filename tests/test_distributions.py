import math

import pytest
import torch

from specflow.mesh import Mesh
from specflow.numerics import averages, distributions
from specflow.numerics.decomposition import SerialDecomposition
from specflow.physics import energetics, kinematics

POINTS = 12
VISCOSITY = 0.01
TOLERANCE = 1e-12
DIMENSIONS = [2, 3]


def make_mesh(dimension: int, points: int = POINTS) -> Mesh:
    decomposition = SerialDecomposition(points, dimension)
    return Mesh(points, 2 * math.pi, dimension, decomposition)


def random_velocity_spectral(mesh: Mesh, *leading: int, seed: int = 0) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    shape = (*leading, mesh.dimension, *mesh.physical_shape)
    field_physical = torch.randn(shape, generator=generator, dtype=mesh.dtype)
    field_spectral = mesh.decomposition.to_spectral(field_physical)
    field_spectral.mul_(mesh.wavenumbers_squared < (mesh.points / 3) ** 2)
    return mesh.project(field_spectral)


def domain_mean(mesh: Mesh, field_physical: torch.Tensor) -> torch.Tensor:
    return distributions.raw_moments(mesh, field_physical, order=1)[0]


def assert_close(actual: torch.Tensor, expected: torch.Tensor) -> None:
    scale = max(expected.abs().max().item(), 1.0)
    assert (actual - expected).abs().max().item() <= TOLERANCE * scale


@pytest.mark.parametrize("dimension", DIMENSIONS)
def test_the_second_moment_of_each_longitudinal_derivative_matches_the_spectrum(
    dimension: int,
) -> None:
    mesh = make_mesh(dimension)
    velocity_spectral = random_velocity_spectral(mesh)

    derivatives_physical = kinematics.longitudinal_derivatives_physical(
        mesh, velocity_spectral
    )
    moments = distributions.raw_moments(mesh, derivatives_physical)

    density_spectral = (
        velocity_spectral * mesh.derivative_wavenumbers
    ).abs().square() * mesh.parseval_weights
    assert moments.shape == (4, dimension)
    assert_close(moments[1], mesh.decomposition.sum(density_spectral))


def test_the_longitudinal_derivatives_of_a_shear_vanish_and_of_a_strain_do_not() -> (
    None
):
    mesh = make_mesh(2)
    x, y = mesh.coordinates[0], mesh.coordinates[1]
    velocity_physical = torch.stack([torch.sin(x) + torch.sin(y), torch.cos(x)])

    derivatives_physical = kinematics.longitudinal_derivatives_physical(
        mesh, mesh.decomposition.to_spectral(velocity_physical)
    )

    assert_close(derivatives_physical[0], torch.cos(x))
    assert_close(derivatives_physical[1], torch.zeros_like(x))


@pytest.mark.parametrize("dimension", DIMENSIONS)
def test_the_volume_average_of_the_dissipation_field_is_the_dissipation_rate(
    dimension: int,
) -> None:
    mesh = make_mesh(dimension)
    velocity_spectral = random_velocity_spectral(mesh, 2)
    gradient_physical = mesh.decomposition.to_physical(
        kinematics.velocity_gradient_spectral(mesh, velocity_spectral)
    )

    dissipation_physical = energetics.dissipation_physical(
        mesh, gradient_physical, VISCOSITY
    )

    assert dissipation_physical.shape == (2, *mesh.physical_shape)
    assert dissipation_physical.min().item() >= 0
    expected = energetics.dissipation_rate(mesh, velocity_spectral, VISCOSITY)
    assert_close(averages.volume_average(mesh, dissipation_physical), expected)


@pytest.mark.parametrize("dimension", DIMENSIONS)
def test_the_mean_enstrophy_field_is_the_enstrophy(dimension: int) -> None:
    mesh = make_mesh(dimension)
    velocity_spectral = random_velocity_spectral(mesh, 2)
    vorticity_physical = mesh.decomposition.to_physical(
        kinematics.vorticity_spectral(mesh, velocity_spectral)
    )

    local_physical = energetics.enstrophy_physical(mesh, vorticity_physical)

    assert local_physical.shape == (2, *mesh.physical_shape)
    expected = energetics.enstrophy(mesh, velocity_spectral)
    assert_close(domain_mean(mesh, local_physical), expected)


def reference_counts(field_physical: torch.Tensor, edges: torch.Tensor) -> torch.Tensor:
    values = field_physical.flatten(-2)
    bins = [values < edges[0]]
    bins += [(values >= low) & (values < high) for low, high in zip(edges, edges[1:])]
    bins.append(values >= edges[-1])
    return torch.stack([inside.sum(-1) for inside in bins], dim=-1)


def test_histogram_counts_match_a_count_over_the_same_edges() -> None:
    mesh = make_mesh(2)
    velocity_spectral = random_velocity_spectral(mesh)
    derivatives_physical = kinematics.longitudinal_derivatives_physical(
        mesh, velocity_spectral
    )
    edges = torch.linspace(-0.5, 0.5, 11, dtype=mesh.dtype)

    counts = distributions.histogram(mesh, derivatives_physical, bound=0.5, bins=10)

    assert torch.equal(counts, reference_counts(derivatives_physical, edges))


def test_standardized_moments_of_a_sine_match_their_closed_forms() -> None:
    mesh = make_mesh(1, 16)
    field_physical = 1 + 2 * torch.sin(mesh.coordinates[0])

    mean, variance, skewness, flatness = distributions.standardized_moments(
        distributions.raw_moments(mesh, field_physical)
    )

    assert mean.item() == pytest.approx(1, rel=1e-14)
    assert variance.item() == pytest.approx(2, rel=1e-14)
    assert skewness.item() == pytest.approx(0, abs=1e-14)
    assert flatness.item() == pytest.approx(1.5, rel=1e-14)


def test_the_density_of_uniform_counts_integrates_to_the_in_range_fraction() -> None:
    edges = torch.logspace(-2, 1, 7, dtype=torch.float64)
    counts = torch.ones(2, 8, dtype=torch.float64)

    density = distributions.probability_density(counts, edges)

    assert density.shape == (2, 6)
    integral = (density * edges.diff()).sum(-1)
    assert integral.tolist() == pytest.approx([6 / 8, 6 / 8], rel=1e-14)


def test_the_density_of_counts_divides_each_bin_by_its_width() -> None:
    edges = torch.tensor([0.0, 1.0, 3.0], dtype=torch.float64)
    counts = torch.tensor([0, 2, 2, 0])

    density = distributions.probability_density(counts, edges)

    assert density.dtype == torch.float64
    assert density.tolist() == pytest.approx([0.5, 0.25], rel=1e-14)
