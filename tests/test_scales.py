import math
from collections.abc import Callable

import pytest
import torch

from specflow.graph.expressions import Constant, Expression, Leaf
from specflow.graph.plan import evaluate
from specflow.mesh import Mesh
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


def of_taylor_green(
    mesh: Mesh, build: Callable[[Expression], Expression]
) -> torch.Tensor:
    return evaluate(build(Leaf("velocity", taylor_green_spectral(mesh))), mesh)


def spectrum_of(mesh: Mesh, velocity_spectral: torch.Tensor) -> torch.Tensor:
    return evaluate(EnergySpectrum(Leaf("velocity", velocity_spectral)), mesh)


def assert_matches(actual: torch.Tensor, expected: float) -> None:
    assert actual.item() == pytest.approx(expected, rel=TOLERANCE)


def test_the_point_scales_match_the_taylor_green_vortex() -> None:
    mesh = make_mesh()

    def scale(
        build: Callable[[Expression, Expression], Expression],
    ) -> torch.Tensor:
        return of_taylor_green(
            mesh,
            lambda velocity: build(
                FluctuationKineticEnergy(velocity),
                DissipationRate(velocity, VISCOSITY),
            ),
        )

    rms = scale(lambda energy, dissipation: ComponentRmsVelocity(energy))
    microscale = scale(
        lambda energy, dissipation: TaylorMicroscale(energy, dissipation, VISCOSITY)
    )
    reynolds = scale(
        lambda energy, dissipation: TaylorReynoldsNumber(energy, dissipation, VISCOSITY)
    )
    length = scale(lambda energy, dissipation: KolmogorovLength(dissipation, VISCOSITY))
    time = scale(lambda energy, dissipation: KolmogorovTime(dissipation, VISCOSITY))
    resolution = scale(lambda energy, dissipation: Resolution(dissipation, VISCOSITY))

    kolmogorov = (4 * VISCOSITY**2 / 3) ** 0.25
    assert_matches(rms, math.sqrt(1 / 12))
    assert_matches(microscale, math.sqrt(5 / 3))
    assert_matches(reynolds, math.sqrt(5) / (6 * VISCOSITY))
    assert_matches(length, kolmogorov)
    assert_matches(time, math.sqrt(4 / 3))
    assert_matches(resolution, POINTS / 3 * kolmogorov)


def test_the_large_scales_match_the_taylor_green_vortex() -> None:
    mesh = make_mesh()

    def of_spectrum(build: Callable[[Expression], Expression]) -> torch.Tensor:
        return of_taylor_green(mesh, lambda velocity: build(EnergySpectrum(velocity)))

    length = of_spectrum(IntegralLength)
    time = of_spectrum(LargeEddyTime)

    assert_matches(length, 3 * math.pi / 8)
    assert_matches(time, 3 * math.sqrt(3) * math.pi / 4)


def test_the_large_scales_do_not_depend_on_the_domain_length_in_its_units() -> None:
    length = 3.0
    mesh = Mesh(POINTS, length, 3)
    x, y, z = mesh.coordinates.mul(2 * math.pi / length)
    velocity_physical = torch.stack(
        [
            torch.sin(x) * torch.cos(y) * torch.cos(z),
            -torch.cos(x) * torch.sin(y) * torch.cos(z),
            torch.zeros_like(x),
        ]
    )
    spectrum = spectrum_of(mesh, mesh.decomposition.to_spectral(velocity_physical))

    integral = evaluate(IntegralLength(Leaf("spectrum", spectrum)), mesh)
    time = evaluate(LargeEddyTime(Leaf("spectrum", spectrum)), mesh)

    unit = length / (2 * math.pi)
    assert_matches(integral, 3 * math.pi / 8 * unit)
    assert_matches(time, 3 * math.sqrt(3) * math.pi / 4 * unit)


def test_the_point_scales_are_infinite_at_zero_dissipation() -> None:
    mesh = make_mesh()
    dissipation = Constant(0.0)

    scales: list[Callable[[Expression], Expression]] = [
        lambda velocity: TaylorMicroscale(
            FluctuationKineticEnergy(velocity), dissipation, VISCOSITY
        ),
        lambda velocity: TaylorReynoldsNumber(
            FluctuationKineticEnergy(velocity), dissipation, VISCOSITY
        ),
        lambda velocity: KolmogorovLength(dissipation, VISCOSITY),
        lambda velocity: KolmogorovTime(dissipation, VISCOSITY),
    ]

    for scale in scales:
        assert math.isinf(of_taylor_green(mesh, scale).item())
