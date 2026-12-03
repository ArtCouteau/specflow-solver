import math

import pytest
import torch

from specflow.dealiasing import TwoThirdsDealiasing
from specflow.decomposition import SerialDecomposition
from specflow.equation import Equation
from specflow.mesh import Mesh
from specflow.processing import averages, diagnostics
from specflow.terms import Diffusion, DivergenceAdvection

POINTS = 8
VISCOSITY = 1 / 1600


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


def test_the_3d_taylor_green_vortex_matches_the_reference_first_row() -> None:
    mesh = make_mesh(3)
    velocity_spectral = taylor_green_spectral(mesh)

    energy = diagnostics.kinetic_energy(mesh, velocity_spectral)
    dissipation = diagnostics.dissipation_rate(mesh, velocity_spectral, VISCOSITY)
    enstrophy = diagnostics.enstrophy(mesh, velocity_spectral)

    assert energy.item() == pytest.approx(0.125, rel=1e-14)
    assert dissipation.item() == pytest.approx(0.75 * VISCOSITY, rel=1e-14)
    assert enstrophy.item() == pytest.approx(0.375, rel=1e-14)


def test_the_2d_taylor_green_vortex_has_known_energy_and_enstrophy() -> None:
    mesh = make_mesh(2)
    velocity_spectral = taylor_green_spectral(mesh)

    energy = diagnostics.kinetic_energy(mesh, velocity_spectral)
    dissipation = diagnostics.dissipation_rate(mesh, velocity_spectral, VISCOSITY)
    enstrophy = diagnostics.enstrophy(mesh, velocity_spectral)

    assert energy.item() == pytest.approx(0.25, rel=1e-14)
    assert dissipation.item() == pytest.approx(VISCOSITY, rel=1e-14)
    assert enstrophy.item() == pytest.approx(0.5, rel=1e-14)


def test_the_enstrophy_of_a_1d_mesh_raises() -> None:
    mesh = make_mesh(1)

    with pytest.raises(ValueError, match="1D"):
        diagnostics.enstrophy(mesh, torch.zeros(1, 5, dtype=mesh.complex_dtype))


@pytest.mark.parametrize("dimension", [1, 2, 3])
def test_the_dissipation_rate_is_minus_the_mean_power_of_diffusion(
    dimension: int,
) -> None:
    mesh = make_mesh(dimension)
    generator = torch.Generator().manual_seed(0)
    shape = (2, dimension, *mesh.physical_shape)
    velocity_physical = torch.randn(shape, generator=generator, dtype=mesh.dtype)
    velocity_spectral = mesh.decomposition.to_spectral(velocity_physical)

    rate = diagnostics.dissipation_rate(mesh, velocity_spectral, VISCOSITY)

    diffusion_spectral = VISCOSITY * mesh.laplacian(velocity_spectral)
    diffusion_physical = mesh.decomposition.to_physical(diffusion_spectral)
    power_physical = (velocity_physical * diffusion_physical).sum(dim=1)
    expected = -averages.volume_average(mesh, power_physical)
    assert rate.shape == (2,)
    torch.testing.assert_close(rate, expected, rtol=1e-13, atol=1e-16)


def test_a_divergence_free_field_has_zero_rms_divergence() -> None:
    mesh = make_mesh(3)

    rms = diagnostics.divergence_rms(mesh, taylor_green_spectral(mesh))

    assert rms.item() <= 1e-15


def test_the_rms_divergence_of_a_gradient_is_known() -> None:
    mesh = make_mesh(2)
    x = mesh.coordinates[0]
    velocity_physical = torch.stack([-torch.sin(x), torch.zeros_like(x)])

    rms = diagnostics.divergence_rms(
        mesh, mesh.decomposition.to_spectral(velocity_physical)
    )

    assert rms.item() == pytest.approx(1 / math.sqrt(2), rel=1e-14)


def test_the_velocity_gradient_holds_the_derivative_along_the_last_axis() -> None:
    mesh = make_mesh(2)
    x, y = mesh.coordinates[0], mesh.coordinates[1]
    velocity_physical = torch.stack([torch.sin(x) * torch.cos(2 * y), torch.cos(x)])

    gradient_spectral = diagnostics.velocity_gradient_spectral(
        mesh, mesh.decomposition.to_spectral(velocity_physical)
    )

    expected = torch.stack(
        [
            torch.stack(
                [torch.cos(x) * torch.cos(2 * y), -2 * torch.sin(x) * torch.sin(2 * y)]
            ),
            torch.stack([-torch.sin(x), torch.zeros_like(x)]),
        ]
    )
    gradient_physical = mesh.decomposition.to_physical(gradient_spectral)
    assert gradient_physical.shape == (2, 2, *mesh.physical_shape)
    torch.testing.assert_close(gradient_physical, expected, rtol=0.0, atol=1e-14)


def test_the_vorticity_of_a_2d_taylor_green_vortex_is_a_scalar() -> None:
    mesh = make_mesh(2)
    x, y = mesh.coordinates[0], mesh.coordinates[1]

    vorticity_spectral = diagnostics.vorticity_spectral(
        mesh, taylor_green_spectral(mesh)
    )

    vorticity_physical = mesh.decomposition.to_physical(vorticity_spectral)
    assert vorticity_physical.shape == mesh.physical_shape
    expected = 2 * torch.sin(x) * torch.sin(y)
    torch.testing.assert_close(vorticity_physical, expected, rtol=0.0, atol=1e-14)


def test_the_vorticity_of_a_3d_taylor_green_vortex_is_a_vector() -> None:
    mesh = make_mesh(3)
    x, y, z = mesh.coordinates[0], mesh.coordinates[1], mesh.coordinates[2]

    vorticity_spectral = diagnostics.vorticity_spectral(
        mesh, taylor_green_spectral(mesh)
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


def test_diagnostics_keep_the_leading_axes_on_the_device() -> None:
    mesh = make_mesh(2)
    velocity_spectral = taylor_green_spectral(mesh)
    ensemble_spectral = torch.stack([velocity_spectral, 2 * velocity_spectral])

    energy = diagnostics.kinetic_energy(mesh, ensemble_spectral)

    assert energy.shape == (2,)
    assert energy.dtype == mesh.dtype
    assert energy.device == mesh.wavenumbers.device
    assert energy.tolist() == pytest.approx([0.25, 1.0], rel=1e-14)


@pytest.mark.parametrize("dimension", [2, 3])
def test_the_fluctuation_kinetic_energy_ignores_a_uniform_mean(dimension: int) -> None:
    mesh = make_mesh(dimension)
    velocity_spectral = taylor_green_spectral(mesh)
    shifted_spectral = velocity_spectral.clone()
    shifted_spectral[(..., *mesh.dimension * (0,))] += 0.3

    fluctuation = diagnostics.fluctuation_kinetic_energy(mesh, shifted_spectral)

    expected = diagnostics.kinetic_energy(mesh, velocity_spectral)
    assert fluctuation.item() == pytest.approx(expected.item(), rel=1e-14)
    assert diagnostics.kinetic_energy(mesh, shifted_spectral) > fluctuation


def random_spectral(mesh: Mesh, *leading: int, seed: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    shape = (*leading, mesh.dimension, *mesh.physical_shape)
    field_physical = torch.randn(shape, generator=generator, dtype=mesh.dtype)
    return mesh.project(mesh.decomposition.to_spectral(field_physical))


def make_equations(mesh: Mesh) -> list[Equation]:
    velocity_terms = [
        Diffusion(mesh, "velocity", VISCOSITY, components=(3,)),
        DivergenceAdvection(mesh, TwoThirdsDealiasing(mesh), "velocity"),
    ]
    return [
        Equation("momentum", "velocity", velocity_terms, projection=mesh.project),
        Equation("transport", "scalar", [Diffusion(mesh, "scalar", 0.2)]),
    ]


def test_a_contribution_is_the_named_term_of_the_named_equation() -> None:
    mesh = make_mesh(3)
    equations = make_equations(mesh)
    state = {
        "velocity": random_spectral(mesh, seed=0),
        "scalar": random_spectral(mesh, seed=1)[0],
    }

    for equation in equations:
        for term, expected in equation.contributions(state, 0.5).items():
            contribution = diagnostics.contribution_spectral(
                equations, state, 0.5, equation=equation.name, term=term
            )

            assert torch.equal(contribution, expected)


def test_the_contribution_of_an_unknown_equation_raises() -> None:
    mesh = make_mesh(3)
    state = {"velocity": random_spectral(mesh, seed=0)}

    with pytest.raises(ValueError, match="energy"):
        diagnostics.contribution_spectral(
            make_equations(mesh), state, 0.0, equation="energy", term="diffusion"
        )
