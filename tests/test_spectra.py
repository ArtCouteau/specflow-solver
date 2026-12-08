import math

import pytest
import torch

from specflow.equation import Equation
from specflow.graph.expressions import Input
from specflow.graph.plan import Plan, evaluate
from specflow.mesh import Mesh
from specflow.numerics.dealiasing import TwoThirdsDealiasing
from specflow.numerics.spectral import Project
from specflow.numerics.shells import Shells, ShellIntegral, SpectralFlux
from specflow.physics.energetics import (
    DissipationRate,
    FluctuationKineticEnergy,
    KineticEnergy,
)
from specflow.physics.spectra import BudgetSpectrum, EnergySpectrum
from specflow.terms import AdvectionDivergenceFormVector, Diffusion

POINTS = 12
TOLERANCE = 1e-14
VISCOSITY = 0.1


def make_mesh(dimension: int, length: float = 2 * math.pi) -> Mesh:
    return Mesh(POINTS, length, dimension)


def velocity_spectral(mesh: Mesh, *leading: int, seed: int = 0) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    shape = (*leading, mesh.dimension, *mesh.physical_shape)
    field_physical = torch.randn(shape, generator=generator, dtype=mesh.dtype)
    field_spectral = mesh.decomposition.to_spectral(field_physical)
    integers_squared = mesh.wavenumbers_squared * (mesh.length / (2 * math.pi)) ** 2
    field_spectral.mul_(integers_squared < (POINTS / 3) ** 2)
    return evaluate(Project(Input("field")), mesh, field=field_spectral)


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


def shell_width(mesh: Mesh) -> float:
    return 2 * math.pi / mesh.length


def navier_stokes(mesh: Mesh) -> Equation:
    terms = [
        Diffusion(mesh, VISCOSITY),
        AdvectionDivergenceFormVector(
            TwoThirdsDealiasing(mesh), variable="velocity", velocity="velocity"
        ),
    ]
    return Equation("velocity", terms, projection=Project)


def budget_spectra(
    mesh: Mesh, velocity_spectral: torch.Tensor
) -> dict[str, torch.Tensor]:
    shells = Shells()
    velocity = Input("velocity")
    state, time = {"velocity": velocity}, Input("time")
    equation = navier_stokes(mesh)
    names = ("diffusion", "advection")
    budgets = {
        name: BudgetSpectrum(velocity, equation.contribution(term, state, time), shells)
        for name, term in zip(names, equation.terms, strict=True)
    }
    return Plan(budgets, mesh, name="budget spectra").evaluate(
        velocity=velocity_spectral
    )


def energies(mesh: Mesh, velocity_spectral: torch.Tensor) -> dict[str, torch.Tensor]:
    velocity = Input("velocity")
    requests = {
        "spectrum": EnergySpectrum(velocity, Shells()),
        "energy": KineticEnergy(velocity),
        "fluctuation": FluctuationKineticEnergy(velocity),
    }
    return Plan(requests, mesh, name="energies").evaluate(velocity=velocity_spectral)


def spectral_flux(mesh: Mesh, spectrum: torch.Tensor) -> torch.Tensor:
    flux = SpectralFlux(Input("spectrum"), Shells())
    return evaluate(flux, mesh, spectrum=spectrum)


def assert_budget_close(
    actual: torch.Tensor, expected: torch.Tensor, scale: torch.Tensor
) -> None:
    atol = TOLERANCE * max(float(scale.abs().max().item()), 1.0)
    torch.testing.assert_close(actual, expected, rtol=0, atol=atol)


def assert_sums_to_the_energies(mesh: Mesh, velocity_spectral: torch.Tensor) -> None:
    results = energies(mesh, velocity_spectral)

    spectrum, energy = results["spectrum"], results["energy"]
    fluctuation = results["fluctuation"]
    total = spectrum.sum(-1) * shell_width(mesh)
    without_mean = spectrum[..., 1:].sum(-1) * shell_width(mesh)
    torch.testing.assert_close(total, energy, rtol=TOLERANCE, atol=0)
    torch.testing.assert_close(without_mean, fluctuation, rtol=TOLERANCE, atol=0)


@pytest.mark.parametrize("dimension", [2, 3])
def test_the_spectrum_of_a_random_velocity_sums_to_its_energies(dimension: int) -> None:
    length = 3.0
    mesh = make_mesh(dimension, length)
    velocity = velocity_spectral(mesh)

    results = energies(mesh, velocity)
    assert results["fluctuation"] < results["energy"]
    assert_sums_to_the_energies(mesh, velocity)


def test_the_taylor_green_vortex_lies_in_one_shell() -> None:
    mesh = make_mesh(3)
    shell = round(math.sqrt(3))

    spectrum = energies(mesh, taylor_green_spectral(mesh))["spectrum"]

    expected = torch.zeros_like(spectrum)
    expected[shell] = 0.125 / shell_width(mesh)
    torch.testing.assert_close(spectrum, expected, rtol=TOLERANCE, atol=TOLERANCE)


def test_the_diffusion_budget_spectrum_sums_to_minus_the_dissipation() -> None:
    mesh = make_mesh(3)
    velocity = velocity_spectral(mesh)

    diffusion = budget_spectra(mesh, velocity)["diffusion"]

    dissipation_rate = DissipationRate(Input("velocity"), VISCOSITY)
    dissipation = evaluate(dissipation_rate, mesh, velocity=velocity)
    total = diffusion.sum(-1) * shell_width(mesh)
    assert_budget_close(total, -dissipation, dissipation)


def test_advection_moves_the_energy_of_a_random_velocity_between_shells() -> None:
    dimension = 3
    mesh = make_mesh(dimension)
    velocity = velocity_spectral(mesh)
    advection = budget_spectra(mesh, velocity)["advection"]

    pi = spectral_flux(mesh, advection)

    assert advection.abs().max() > 1e3 * TOLERANCE
    assert pi.abs().max() > 1e3 * TOLERANCE


def test_the_shell_integral_of_the_forcing_budget_spectrum_is_the_injection_rate() -> (
    None
):
    dimension = 3
    mesh = make_mesh(dimension, 3.0)
    shells = Shells()
    velocity = velocity_spectral(mesh, 2, seed=0)
    forcing = velocity_spectral(mesh, 2, seed=1)
    budget = BudgetSpectrum(Input("velocity"), Input("forcing"), shells)

    rate = evaluate(
        ShellIntegral(budget, shells), mesh, velocity=velocity, forcing=forcing
    )

    to_physical = mesh.decomposition.to_physical
    product_physical = to_physical(velocity) * to_physical(forcing)
    spatial = tuple(range(-dimension, 0))
    expected = product_physical.sum(-dimension - 1).mean(dim=spatial)
    assert rate.shape == (2,)
    assert rate.dtype == mesh.dtype
    assert rate.device == mesh.device
    assert_budget_close(rate, expected, expected)


def test_the_shell_integral_of_the_budget_spectrum_of_single_modes_is_known() -> None:
    phase = 1.0
    mesh = make_mesh(3)
    shells = Shells()
    z = mesh.coordinates[2]
    zero = torch.zeros_like(z)
    velocity_physical = torch.stack([1.5 * torch.cos(2 * z), zero, zero])
    forcing_physical = torch.stack([0.4 * torch.cos(2 * z + phase), zero, zero])
    budget = BudgetSpectrum(Input("velocity"), Input("forcing"), shells)

    rate = evaluate(
        ShellIntegral(budget, shells),
        mesh,
        velocity=mesh.decomposition.to_spectral(velocity_physical),
        forcing=mesh.decomposition.to_spectral(forcing_physical),
    )

    expected = 0.5 * 1.5 * 0.4 * math.cos(phase)
    assert rate.item() == pytest.approx(expected, rel=1e-14, abs=1e-15)
