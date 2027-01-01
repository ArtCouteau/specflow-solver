from collections.abc import Callable

import pytest
import torch

from fields import make_mesh
from specflow.graph.expressions import Capture
from specflow.graph.plan import evaluate
from specflow.mesh import Mesh
from specflow.numerics.shells import ShellWavenumbers
from specflow.numerics.spectral import Divergence
from specflow.physics import flows
from specflow.physics.spectra import EnergySpectrum

POINTS = 12
TOLERANCE = 1e-14
DIMENSIONS = [2, 3]


def prescribed_spectrum(mesh: Mesh) -> torch.Tensor:
    wavenumbers = evaluate(ShellWavenumbers(), mesh)
    width = mesh.wavenumber_spacing
    peak = 3 * width
    spectrum = wavenumbers.pow(4).mul_(torch.exp(-2 * (wavenumbers / peak) ** 2))
    return spectrum.mul_(wavenumbers <= (POINTS // 2 - 1) * width)


def random_velocity(mesh: Mesh, seed: int = 0) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return flows.random_velocity_spectral(mesh, prescribed_spectrum(mesh), generator)


@pytest.mark.parametrize("dimension", DIMENSIONS)
def test_the_energy_spectrum_equals_the_prescribed_one(dimension: int) -> None:
    length = 3.0
    mesh = make_mesh(POINTS, dimension, length)
    spectrum = prescribed_spectrum(mesh)

    velocity_spectral = random_velocity(mesh)

    spectrum_expression = EnergySpectrum(Capture("velocity", velocity_spectral))
    actual = evaluate(spectrum_expression, mesh)
    atol = TOLERANCE * float(spectrum.max().item())
    torch.testing.assert_close(actual, spectrum, rtol=TOLERANCE, atol=atol)


def taylor_green_2d(length: float) -> torch.Tensor:
    mesh = make_mesh(POINTS, 2, length)
    velocity_physical = flows.taylor_green_2d_physical(mesh, 0.1, 0.5)
    return mesh.decomposition.to_spectral(velocity_physical)


def taylor_green_3d(length: float) -> torch.Tensor:
    mesh = make_mesh(POINTS, 3, length)
    return mesh.decomposition.to_spectral(flows.taylor_green_3d_physical(mesh))


def random_2d(length: float) -> torch.Tensor:
    return random_velocity(make_mesh(POINTS, 2, length))


def random_3d(length: float) -> torch.Tensor:
    return random_velocity(make_mesh(POINTS, 3, length))


@pytest.mark.parametrize(
    "velocity", [taylor_green_2d, taylor_green_3d, random_2d, random_3d]
)
def test_every_navier_stokes_initial_velocity_is_divergence_free(
    velocity: Callable[[float], torch.Tensor],
) -> None:
    length = 3.0
    velocity_spectral = velocity(length)
    mesh = make_mesh(POINTS, velocity_spectral.shape[0], length)

    divergence_spectral = evaluate(
        Divergence(Capture("velocity", velocity_spectral)), mesh
    )

    scale = float(mesh.wavenumbers.abs().max() * velocity_spectral.abs().max())
    torch.testing.assert_close(
        divergence_spectral,
        torch.zeros_like(divergence_spectral),
        rtol=0,
        atol=TOLERANCE * scale,
    )


def test_the_random_velocity_has_no_mean() -> None:
    dimension = 3
    mesh = make_mesh(POINTS, dimension)

    velocity_spectral = random_velocity(mesh)

    mean = velocity_spectral[(..., *dimension * (0,))]
    assert torch.equal(mean, torch.zeros_like(mean))


def test_the_velocity_is_real() -> None:
    dimension = 3
    mesh = make_mesh(POINTS, dimension)

    velocity_spectral = random_velocity(mesh)

    velocity_physical = mesh.decomposition.to_physical(velocity_spectral)
    roundtrip_spectral = mesh.decomposition.to_spectral(velocity_physical)
    torch.testing.assert_close(
        roundtrip_spectral, velocity_spectral, rtol=0, atol=TOLERANCE
    )
