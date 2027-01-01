import pytest
import torch

from fields import assert_round_off, make_mesh, random_velocity_spectral
from specflow.graph.expressions import Capture
from specflow.graph.plan import evaluate
from specflow.mesh import Mesh
from specflow.numerics.distributions import (
    ProbabilityDensity,
    RawMoments,
    StandardizedMoments,
)
from specflow.numerics.reductions import VolumeAverage
from specflow.numerics.spectral import ToPhysical
from specflow.physics.energetics import (
    DissipationPhysical,
    DissipationRate,
    Enstrophy,
    EnstrophyPhysical,
)
from specflow.physics.kinematics import (
    LongitudinalDerivativesPhysical,
    StrainRateTensorPhysical,
    VorticitySpectral,
)

POINTS = 12
VISCOSITY = 0.01
TOLERANCE = 1e-12
MOMENT_TOLERANCE = 1e-14


def longitudinal_derivatives(
    mesh: Mesh, velocity_spectral: torch.Tensor
) -> torch.Tensor:
    velocity = Capture("velocity", velocity_spectral)
    return evaluate(LongitudinalDerivativesPhysical(velocity), mesh)


def domain_mean(mesh: Mesh, field_physical: torch.Tensor) -> torch.Tensor:
    return evaluate(RawMoments(Capture("field", field_physical), order=1), mesh)[0]


def test_the_second_moment_of_each_longitudinal_derivative_matches_the_spectrum() -> (
    None
):
    dimension = 3
    mesh = make_mesh(POINTS, dimension)
    velocity_spectral = random_velocity_spectral(mesh)

    velocity = Capture("velocity", velocity_spectral)
    moments = evaluate(RawMoments(LongitudinalDerivativesPhysical(velocity)), mesh)

    density_spectral = (
        velocity_spectral * mesh.wavenumbers
    ).abs().square() * mesh.parseval_weights
    assert moments.shape == (4, dimension)
    expected = mesh.decomposition.sum(density_spectral)
    assert_round_off(moments[1], expected, tolerance=TOLERANCE)


def test_the_longitudinal_derivatives_of_a_shear_vanish_and_of_a_strain_do_not() -> (
    None
):
    mesh = make_mesh(POINTS, 2)
    x, y = mesh.coordinates()[0], mesh.coordinates()[1]
    velocity_physical = torch.stack([torch.sin(x) + torch.sin(y), torch.cos(x)])

    derivatives_physical = longitudinal_derivatives(
        mesh, mesh.decomposition.to_spectral(velocity_physical)
    )

    assert_round_off(derivatives_physical[0], torch.cos(x), tolerance=TOLERANCE)
    assert_round_off(derivatives_physical[1], torch.zeros_like(x), tolerance=TOLERANCE)


def test_the_volume_average_of_the_dissipation_field_is_the_dissipation_rate() -> None:
    dimension = 3
    mesh = make_mesh(POINTS, dimension)
    velocity_spectral = random_velocity_spectral(mesh, 2)
    velocity = Capture("velocity", velocity_spectral)
    dissipation = DissipationPhysical(StrainRateTensorPhysical(velocity), VISCOSITY)

    dissipation_physical = evaluate(dissipation, mesh)

    assert dissipation_physical.shape == (2, *mesh.physical_shape)
    assert dissipation_physical.min().item() >= 0
    expected = evaluate(DissipationRate(velocity, VISCOSITY), mesh)
    field = Capture("field", dissipation_physical)
    average = evaluate(VolumeAverage(field), mesh)
    assert_round_off(average, expected, tolerance=TOLERANCE)


def test_the_mean_enstrophy_field_is_the_enstrophy() -> None:
    dimension = 3
    mesh = make_mesh(POINTS, dimension)
    velocity_spectral = random_velocity_spectral(mesh, 2)
    velocity = Capture("velocity", velocity_spectral)
    local = EnstrophyPhysical(ToPhysical(VorticitySpectral(velocity)))

    local_physical = evaluate(local, mesh)

    assert local_physical.shape == (2, *mesh.physical_shape)
    expected = evaluate(Enstrophy(velocity), mesh)
    assert_round_off(domain_mean(mesh, local_physical), expected, tolerance=TOLERANCE)


def test_standardized_moments_of_a_sine_match_their_closed_forms() -> None:
    mesh = make_mesh(16, 1)
    field_physical = 1 + 2 * torch.sin(mesh.coordinates()[0])

    field = Capture("field", field_physical)
    mean, variance, skewness, flatness = evaluate(
        StandardizedMoments(RawMoments(field)), mesh
    )

    assert mean.item() == pytest.approx(1, rel=MOMENT_TOLERANCE, abs=0)
    assert variance.item() == pytest.approx(2, rel=MOMENT_TOLERANCE, abs=0)
    assert skewness.item() == pytest.approx(0, abs=MOMENT_TOLERANCE)
    assert flatness.item() == pytest.approx(1.5, rel=MOMENT_TOLERANCE, abs=0)


def probability_density(counts: torch.Tensor, edges: torch.Tensor) -> torch.Tensor:
    density = ProbabilityDensity(Capture("counts", counts), Capture("edges", edges))
    return evaluate(density, make_mesh(POINTS, 1))


def test_the_density_of_uniform_counts_integrates_to_the_in_range_fraction() -> None:
    edges = torch.logspace(-2, 1, 7, dtype=torch.float64)
    counts = torch.ones(2, 8, dtype=torch.float64)

    density = probability_density(counts, edges)

    assert density.shape == (2, 6)
    integral = (density * edges.diff()).sum(-1)
    assert integral.tolist() == pytest.approx(
        [6 / 8, 6 / 8], rel=MOMENT_TOLERANCE, abs=0
    )
