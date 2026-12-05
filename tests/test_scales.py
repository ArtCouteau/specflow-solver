import math

import pytest
import torch

from specflow.mesh import Mesh
from specflow.numerics.decomposition import SerialDecomposition
from specflow.numerics.shells import Shells
from specflow.physics import energetics, scales
from specflow.physics.spectra import energy_spectrum

POINTS = 12
VISCOSITY = 0.01
TOLERANCE = 1e-14


def make_mesh() -> Mesh:
    return Mesh(POINTS, 2 * math.pi, 3, SerialDecomposition(POINTS, 3))


def taylor_green_spectral(mesh: Mesh) -> torch.Tensor:
    x, y, z = mesh.coordinates
    components = [
        torch.sin(x) * torch.cos(y) * torch.cos(z),
        -torch.cos(x) * torch.sin(y) * torch.cos(z),
        torch.zeros_like(x),
    ]
    return mesh.decomposition.to_spectral(torch.stack(components))


def taylor_green_scalars(mesh: Mesh) -> tuple[torch.Tensor, torch.Tensor]:
    velocity = taylor_green_spectral(mesh)
    energy = energetics.fluctuation_kinetic_energy(mesh, velocity)
    return energy, energetics.dissipation_rate(mesh, velocity, VISCOSITY)


def assert_matches(actual: torch.Tensor, expected: float) -> None:
    assert actual.item() == pytest.approx(expected, rel=TOLERANCE)


def test_the_point_scales_match_the_taylor_green_vortex() -> None:
    mesh = make_mesh()
    energy, dissipation = taylor_green_scalars(mesh)

    rms = scales.rms_velocity(energy)
    microscale = scales.taylor_microscale(energy, dissipation, VISCOSITY)
    reynolds = scales.taylor_reynolds_number(energy, dissipation, VISCOSITY)
    length = scales.kolmogorov_length(dissipation, VISCOSITY)
    time = scales.kolmogorov_time(dissipation, VISCOSITY)
    resolution = scales.resolution(mesh, dissipation, VISCOSITY)

    kolmogorov = (4 * VISCOSITY**2 / 3) ** 0.25
    assert_matches(rms, math.sqrt(1 / 12))
    assert_matches(microscale, math.sqrt(5 / 3))
    assert_matches(reynolds, math.sqrt(5) / (6 * VISCOSITY))
    assert_matches(length, kolmogorov)
    assert_matches(time, math.sqrt(4 / 3))
    assert_matches(resolution, POINTS / 3 * kolmogorov)


def test_the_large_scales_match_the_taylor_green_vortex() -> None:
    mesh = make_mesh()
    shells = Shells(mesh)
    spectrum = energy_spectrum(shells, taylor_green_spectral(mesh))

    length = scales.integral_length(spectrum, shells.wavenumbers)
    time = scales.large_eddy_time(spectrum, shells.wavenumbers)

    assert_matches(length, 3 * math.pi / 8)
    assert_matches(time, 3 * math.sqrt(3) * math.pi / 4)


def test_the_large_scales_do_not_depend_on_the_domain_length_in_its_units() -> None:
    length = 3.0
    mesh = Mesh(POINTS, length, 3, SerialDecomposition(POINTS, 3))
    shells = Shells(mesh)
    x, y, z = mesh.coordinates.mul(2 * math.pi / length)
    velocity_physical = torch.stack(
        [
            torch.sin(x) * torch.cos(y) * torch.cos(z),
            -torch.cos(x) * torch.sin(y) * torch.cos(z),
            torch.zeros_like(x),
        ]
    )
    spectrum = energy_spectrum(
        shells, mesh.decomposition.to_spectral(velocity_physical)
    )

    integral = scales.integral_length(spectrum, shells.wavenumbers)
    time = scales.large_eddy_time(spectrum, shells.wavenumbers)

    unit = length / (2 * math.pi)
    assert_matches(integral, 3 * math.pi / 8 * unit)
    assert_matches(time, 3 * math.sqrt(3) * math.pi / 4 * unit)


def test_the_integral_length_leaves_out_the_mean() -> None:
    mesh = make_mesh()
    shells = Shells(mesh)
    spectrum = energy_spectrum(shells, taylor_green_spectral(mesh))
    with_mean = spectrum.clone()
    with_mean[0] = 10.0

    length = scales.integral_length(with_mean, shells.wavenumbers)

    assert_matches(length, 3 * math.pi / 8)
