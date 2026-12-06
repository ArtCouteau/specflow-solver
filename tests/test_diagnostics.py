import math

import pytest
import torch

from specflow.graph.expressions import Expression, Input
from specflow.graph.plan import evaluate
from specflow.mesh import Mesh
from specflow.numerics.averages import VolumeAverage
from specflow.numerics.decomposition import SerialDecomposition
from specflow.numerics.operations import AntisymmetricPart, SymmetricPart
from specflow.physics.energetics import (
    DissipationRate,
    Enstrophy,
    FluctuationKineticEnergy,
    KineticEnergy,
)
from specflow.physics.kinematics import (
    DivergenceRms,
    VelocityGradientPhysical,
    VorticitySpectral,
)

POINTS = 8
VISCOSITY = 1 / 1600
VELOCITY = Input("velocity")


def make_mesh(dimension: int) -> Mesh:
    return Mesh(POINTS, 2 * math.pi, dimension, SerialDecomposition(POINTS, dimension))


def taylor_green_spectral(mesh: Mesh) -> torch.Tensor:
    coordinates = mesh.coordinates
    x, y = coordinates[0], coordinates[1]
    shape = torch.ones_like(x)
    if mesh.dimension == 3:
        shape = torch.cos(coordinates[2])
    components = [
        torch.sin(x) * torch.cos(y) * shape,
        -torch.cos(x) * torch.sin(y) * shape,
    ]
    if mesh.dimension == 3:
        components.append(torch.zeros_like(x))
    return mesh.decomposition.to_spectral(torch.stack(components))


def of_velocity(
    expression: Expression, mesh: Mesh, velocity_spectral: torch.Tensor
) -> torch.Tensor:
    return evaluate(expression, mesh, velocity=velocity_spectral)


def test_the_3d_taylor_green_vortex_matches_the_reference_first_row() -> None:
    mesh = make_mesh(3)
    velocity_spectral = taylor_green_spectral(mesh)

    energy = of_velocity(KineticEnergy(VELOCITY), mesh, velocity_spectral)
    dissipation = of_velocity(
        DissipationRate(VELOCITY, VISCOSITY), mesh, velocity_spectral
    )
    enstrophy = of_velocity(Enstrophy(VELOCITY), mesh, velocity_spectral)

    assert energy.item() == pytest.approx(0.125, rel=1e-14)
    assert dissipation.item() == pytest.approx(0.75 * VISCOSITY, rel=1e-14)
    assert enstrophy.item() == pytest.approx(0.375, rel=1e-14)


def test_the_2d_taylor_green_vortex_has_known_energy_and_enstrophy() -> None:
    mesh = make_mesh(2)
    velocity_spectral = taylor_green_spectral(mesh)

    energy = of_velocity(KineticEnergy(VELOCITY), mesh, velocity_spectral)
    dissipation = of_velocity(
        DissipationRate(VELOCITY, VISCOSITY), mesh, velocity_spectral
    )
    enstrophy = of_velocity(Enstrophy(VELOCITY), mesh, velocity_spectral)

    assert energy.item() == pytest.approx(0.25, rel=1e-14)
    assert dissipation.item() == pytest.approx(VISCOSITY, rel=1e-14)
    assert enstrophy.item() == pytest.approx(0.5, rel=1e-14)


@pytest.mark.parametrize("dimension", [1, 2, 3])
def test_the_dissipation_rate_is_minus_the_mean_power_of_diffusion(
    dimension: int,
) -> None:
    mesh = make_mesh(dimension)
    generator = torch.Generator().manual_seed(0)
    shape = (2, dimension, *mesh.physical_shape)
    velocity_physical = torch.randn(shape, generator=generator, dtype=mesh.dtype)
    velocity_spectral = mesh.decomposition.to_spectral(velocity_physical)

    rate = of_velocity(DissipationRate(VELOCITY, VISCOSITY), mesh, velocity_spectral)

    diffusion_spectral = VISCOSITY * mesh.laplacian(velocity_spectral)
    diffusion_physical = mesh.decomposition.to_physical(diffusion_spectral)
    power_physical = (velocity_physical * diffusion_physical).sum(dim=1)
    expected = -evaluate(VolumeAverage(Input("power")), mesh, power=power_physical)
    assert rate.shape == (2,)
    torch.testing.assert_close(rate, expected, rtol=1e-13, atol=1e-16)


def test_a_divergence_free_field_has_zero_rms_divergence() -> None:
    mesh = make_mesh(3)

    rms = of_velocity(DivergenceRms(VELOCITY), mesh, taylor_green_spectral(mesh))

    assert rms.item() <= 1e-15


def test_the_rms_divergence_of_a_gradient_is_known() -> None:
    mesh = make_mesh(2)
    x = mesh.coordinates[0]
    velocity_physical = torch.stack([-torch.sin(x), torch.zeros_like(x)])

    rms = of_velocity(
        DivergenceRms(VELOCITY), mesh, mesh.decomposition.to_spectral(velocity_physical)
    )

    assert rms.item() == pytest.approx(1 / math.sqrt(2), rel=1e-14)


def test_the_vorticity_of_a_2d_taylor_green_vortex_is_a_scalar() -> None:
    mesh = make_mesh(2)
    x, y = mesh.coordinates[0], mesh.coordinates[1]

    vorticity_spectral = of_velocity(
        VorticitySpectral(VELOCITY), mesh, taylor_green_spectral(mesh)
    )

    vorticity_physical = mesh.decomposition.to_physical(vorticity_spectral)
    assert vorticity_physical.shape == mesh.physical_shape
    expected = 2 * torch.sin(x) * torch.sin(y)
    torch.testing.assert_close(vorticity_physical, expected, rtol=0.0, atol=1e-14)


def test_the_vorticity_of_a_3d_taylor_green_vortex_is_a_vector() -> None:
    mesh = make_mesh(3)
    x, y, z = mesh.coordinates[0], mesh.coordinates[1], mesh.coordinates[2]

    vorticity_spectral = of_velocity(
        VorticitySpectral(VELOCITY), mesh, taylor_green_spectral(mesh)
    )

    expected = torch.stack(
        [
            -torch.cos(x) * torch.sin(y) * torch.sin(z),
            -torch.sin(x) * torch.cos(y) * torch.sin(z),
            2 * torch.sin(x) * torch.sin(y) * torch.cos(z),
        ]
    )
    vorticity_physical = mesh.decomposition.to_physical(vorticity_spectral)
    torch.testing.assert_close(vorticity_physical, expected, rtol=0.0, atol=1e-14)


def test_the_parts_of_the_taylor_green_velocity_gradient_match_their_closed_forms() -> (
    None
):
    mesh = make_mesh(3)
    sin_x, sin_y, sin_z = torch.sin(mesh.coordinates)
    cos_x, cos_y, cos_z = torch.cos(mesh.coordinates)
    gradient = VelocityGradientPhysical(VELOCITY)
    velocity_spectral = taylor_green_spectral(mesh)

    symmetric = of_velocity(SymmetricPart(gradient), mesh, velocity_spectral)
    antisymmetric = of_velocity(AntisymmetricPart(gradient), mesh, velocity_spectral)

    zero = torch.zeros_like(sin_x)
    diagonal = cos_x * cos_y * cos_z
    shear_x = 0.5 * sin_x * cos_y * sin_z
    shear_y = 0.5 * cos_x * sin_y * sin_z
    rotation = sin_x * sin_y * cos_z
    expected_symmetric = torch.stack(
        [
            torch.stack([diagonal, zero, -shear_x]),
            torch.stack([zero, -diagonal, shear_y]),
            torch.stack([-shear_x, shear_y, zero]),
        ]
    )
    expected_antisymmetric = torch.stack(
        [
            torch.stack([zero, -rotation, -shear_x]),
            torch.stack([rotation, zero, shear_y]),
            torch.stack([shear_x, -shear_y, zero]),
        ]
    )
    torch.testing.assert_close(symmetric, expected_symmetric, rtol=0.0, atol=1e-14)
    torch.testing.assert_close(
        antisymmetric, expected_antisymmetric, rtol=0.0, atol=1e-14
    )
    whole = of_velocity(gradient, mesh, velocity_spectral)
    torch.testing.assert_close(symmetric + antisymmetric, whole, rtol=0.0, atol=1e-14)


@pytest.mark.parametrize("dimension", [2, 3])
def test_the_fluctuation_kinetic_energy_ignores_a_uniform_mean(dimension: int) -> None:
    mesh = make_mesh(dimension)
    velocity_spectral = taylor_green_spectral(mesh)
    shifted_spectral = velocity_spectral.clone()
    shifted_spectral[(..., *mesh.dimension * (0,))] += 0.3

    fluctuation = of_velocity(
        FluctuationKineticEnergy(VELOCITY), mesh, shifted_spectral
    )

    expected = of_velocity(KineticEnergy(VELOCITY), mesh, velocity_spectral)
    assert fluctuation.item() == pytest.approx(expected.item(), rel=1e-14)
    assert of_velocity(KineticEnergy(VELOCITY), mesh, shifted_spectral) > fluctuation
