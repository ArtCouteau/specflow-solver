import math

import pytest
import torch

from specflow.graph.expressions import Constant, Expression, Input
from specflow.graph.plan import evaluate
from specflow.mesh import Mesh
from specflow.numerics.shells import Shells
from specflow.physics.energetics import DissipationRate, FluctuationKineticEnergy
from specflow.physics.scales import (
    IntegralLength,
    KolmogorovLength,
    KolmogorovTime,
    LargeEddyTime,
    Resolution,
    ComponentRmsVelocity,
    TaylorMicroscale,
    TaylorReynoldsNumber,
)
from specflow.physics.spectra import EnergySpectrum

POINTS = 12
VISCOSITY = 0.01
TOLERANCE = 1e-14
VELOCITY = Input("velocity")
SPECTRUM = Input("spectrum")


def make_mesh() -> Mesh:
    return Mesh(POINTS, 2 * math.pi, 3)


def taylor_green_spectral(mesh: Mesh) -> torch.Tensor:
    x, y, z = mesh.coordinates
    components = [
        torch.sin(x) * torch.cos(y) * torch.cos(z),
        -torch.cos(x) * torch.sin(y) * torch.cos(z),
        torch.zeros_like(x),
    ]
    return mesh.decomposition.to_spectral(torch.stack(components))


def of_taylor_green(mesh: Mesh, expression: Expression) -> torch.Tensor:
    return evaluate(expression, mesh, velocity=taylor_green_spectral(mesh))


def spectrum_of(
    mesh: Mesh, shells: Shells, velocity_spectral: torch.Tensor
) -> torch.Tensor:
    return evaluate(EnergySpectrum(VELOCITY, shells), mesh, velocity=velocity_spectral)


def assert_matches(actual: torch.Tensor, expected: float) -> None:
    assert actual.item() == pytest.approx(expected, rel=TOLERANCE)


def test_the_point_scales_match_the_taylor_green_vortex() -> None:
    mesh = make_mesh()
    energy = FluctuationKineticEnergy(VELOCITY)
    dissipation = DissipationRate(VELOCITY, VISCOSITY)

    rms = of_taylor_green(mesh, ComponentRmsVelocity(energy))
    microscale = of_taylor_green(mesh, TaylorMicroscale(energy, dissipation, VISCOSITY))
    reynolds = of_taylor_green(
        mesh, TaylorReynoldsNumber(energy, dissipation, VISCOSITY)
    )
    length = of_taylor_green(mesh, KolmogorovLength(dissipation, VISCOSITY))
    time = of_taylor_green(mesh, KolmogorovTime(dissipation, VISCOSITY))
    resolution = of_taylor_green(mesh, Resolution(dissipation, VISCOSITY))

    kolmogorov = (4 * VISCOSITY**2 / 3) ** 0.25
    assert_matches(rms, math.sqrt(1 / 12))
    assert_matches(microscale, math.sqrt(5 / 3))
    assert_matches(reynolds, math.sqrt(5) / (6 * VISCOSITY))
    assert_matches(length, kolmogorov)
    assert_matches(time, math.sqrt(4 / 3))
    assert_matches(resolution, POINTS / 3 * kolmogorov)


def test_the_large_scales_match_the_taylor_green_vortex() -> None:
    mesh = make_mesh()
    shells = Shells()
    spectrum = EnergySpectrum(VELOCITY, shells)

    length = of_taylor_green(mesh, IntegralLength(spectrum, shells))
    time = of_taylor_green(mesh, LargeEddyTime(spectrum, shells))

    assert_matches(length, 3 * math.pi / 8)
    assert_matches(time, 3 * math.sqrt(3) * math.pi / 4)


def test_the_large_scales_do_not_depend_on_the_domain_length_in_its_units() -> None:
    length = 3.0
    mesh = Mesh(POINTS, length, 3)
    shells = Shells()
    x, y, z = mesh.coordinates.mul(2 * math.pi / length)
    velocity_physical = torch.stack(
        [
            torch.sin(x) * torch.cos(y) * torch.cos(z),
            -torch.cos(x) * torch.sin(y) * torch.cos(z),
            torch.zeros_like(x),
        ]
    )
    spectrum = spectrum_of(
        mesh, shells, mesh.decomposition.to_spectral(velocity_physical)
    )

    integral = evaluate(IntegralLength(SPECTRUM, shells), mesh, spectrum=spectrum)
    time = evaluate(LargeEddyTime(SPECTRUM, shells), mesh, spectrum=spectrum)

    unit = length / (2 * math.pi)
    assert_matches(integral, 3 * math.pi / 8 * unit)
    assert_matches(time, 3 * math.sqrt(3) * math.pi / 4 * unit)


def test_the_point_scales_are_infinite_at_zero_dissipation() -> None:
    mesh = make_mesh()
    energy = FluctuationKineticEnergy(VELOCITY)
    dissipation = Constant(0.0)

    scales = [
        TaylorMicroscale(energy, dissipation, VISCOSITY),
        TaylorReynoldsNumber(energy, dissipation, VISCOSITY),
        KolmogorovLength(dissipation, VISCOSITY),
        KolmogorovTime(dissipation, VISCOSITY),
    ]

    for scale in scales:
        assert math.isinf(of_taylor_green(mesh, scale).item())
