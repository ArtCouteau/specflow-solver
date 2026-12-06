import math

import pytest
import torch

from specflow.equation import Equation
from specflow.graph.expressions import Input
from specflow.graph.plan import Plan, evaluate
from specflow.mesh import Mesh
from specflow.numerics.dealiasing import TwoThirdsDealiasing
from specflow.numerics.decomposition import SerialDecomposition
from specflow.numerics.operations import Project
from specflow.numerics.shells import Shells, ShellIntegral, SpectralFlux
from specflow.physics.energetics import (
    DissipationRate,
    FluctuationKineticEnergy,
    KineticEnergy,
)
from specflow.physics.spectra import BudgetSpectrum, EnergySpectrum
from specflow.terms import AdvectionDivergenceForm, Diffusion

POINTS = 12
TOLERANCE = 1e-14
DIMENSIONS = [1, 2, 3]
LENGTHS = [2 * math.pi, 3.0]
VISCOSITY = 0.1


def make_mesh(dimension: int, length: float = 2 * math.pi) -> Mesh:
    decomposition = SerialDecomposition(POINTS, dimension)
    return Mesh(POINTS, length, dimension, decomposition)


def velocity_spectral(mesh: Mesh, *leading: int, seed: int = 0) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    shape = (*leading, mesh.dimension, *mesh.physical_shape)
    field_physical = torch.randn(shape, generator=generator, dtype=mesh.dtype)
    field_spectral = mesh.decomposition.to_spectral(field_physical)
    integers_squared = mesh.wavenumbers_squared * (mesh.length / (2 * math.pi)) ** 2
    field_spectral.mul_(integers_squared < (POINTS / 3) ** 2)
    return mesh.project(field_spectral)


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
        Diffusion(mesh, "velocity", VISCOSITY, components=(mesh.dimension,)),
        AdvectionDivergenceForm(mesh, TwoThirdsDealiasing(mesh), "velocity"),
    ]
    return Equation("momentum", "velocity", terms, projection=Project)


def tendency_spectral(
    mesh: Mesh, equation: Equation, velocity_spectral: torch.Tensor
) -> torch.Tensor:
    velocity = Input("velocity")
    nonlinear = equation.nonlinear_tendency({"velocity": velocity}, Input("time"))
    tendency = nonlinear + equation.linear_operator() * velocity
    return evaluate(tendency, mesh, velocity=velocity_spectral)


def energy_rate(
    mesh: Mesh, velocity_spectral: torch.Tensor, tendency_spectral: torch.Tensor
) -> torch.Tensor:
    velocity, tendency = Input("velocity"), Input("tendency")
    forward = KineticEnergy(velocity + tendency)
    backward = KineticEnergy(velocity - tendency)
    inputs = {"velocity": velocity_spectral, "tendency": tendency_spectral}
    return evaluate((forward - backward) / 2, mesh, **inputs)


def budget_spectra(
    mesh: Mesh, velocity_spectral: torch.Tensor
) -> dict[str, torch.Tensor]:
    shells = Shells(mesh)
    velocity = Input("velocity")
    contributions = navier_stokes(mesh).contributions(
        {"velocity": velocity}, Input("time")
    )
    budgets = {
        name: BudgetSpectrum(velocity, contribution, shells)
        for name, contribution in contributions.items()
    }
    return Plan(budgets, mesh, name="budget spectra").evaluate(
        velocity=velocity_spectral
    )


def energies(mesh: Mesh, velocity_spectral: torch.Tensor) -> dict[str, torch.Tensor]:
    velocity = Input("velocity")
    requests = {
        "spectrum": EnergySpectrum(velocity, Shells(mesh)),
        "energy": KineticEnergy(velocity),
        "fluctuation": FluctuationKineticEnergy(velocity),
    }
    return Plan(requests, mesh, name="energies").evaluate(velocity=velocity_spectral)


def spectral_flux(mesh: Mesh, spectrum: torch.Tensor) -> torch.Tensor:
    flux = SpectralFlux(Input("spectrum"), Shells(mesh))
    return evaluate(flux, mesh, spectrum=spectrum)


def budget_velocity(dimension: int, fixture: str) -> tuple[Mesh, torch.Tensor]:
    mesh = make_mesh(dimension)
    if fixture == "taylor_green":
        return mesh, taylor_green_spectral(mesh)
    return mesh, velocity_spectral(mesh)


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


def test_the_mode_counts_match_a_count_of_the_integer_wavenumbers() -> None:
    mesh = make_mesh(2)
    integers = torch.arange(POINTS) - POINTS // 2
    magnitudes = (integers[:, None] ** 2 + integers[None, :] ** 2).double().sqrt()

    shells = Shells(mesh)

    expected = torch.bincount(magnitudes.round().long().flatten())
    assert torch.equal(shells.counts, expected)


@pytest.mark.parametrize("length", LENGTHS)
def test_the_shell_centres_are_multiples_of_the_shell_width(length: float) -> None:
    mesh = make_mesh(3, length)

    shells = Shells(mesh)

    expected = torch.arange(len(shells.wavenumbers), dtype=mesh.dtype)
    expected.mul_(shell_width(mesh))
    assert shells.wavenumbers.dtype == mesh.dtype
    assert shells.wavenumbers.device == mesh.device
    torch.testing.assert_close(shells.wavenumbers, expected, rtol=TOLERANCE, atol=0)


@pytest.mark.parametrize("length", LENGTHS)
@pytest.mark.parametrize("dimension", DIMENSIONS)
def test_the_spectrum_of_a_random_velocity_sums_to_its_energies(
    dimension: int, length: float
) -> None:
    mesh = make_mesh(dimension, length)
    velocity = velocity_spectral(mesh)

    results = energies(mesh, velocity)
    assert results["fluctuation"] < results["energy"]
    assert_sums_to_the_energies(mesh, velocity)


@pytest.mark.parametrize("dimension", [2, 3])
def test_the_spectrum_of_the_taylor_green_vortex_sums_to_its_energies(
    dimension: int,
) -> None:
    mesh = make_mesh(dimension)

    assert_sums_to_the_energies(mesh, taylor_green_spectral(mesh))


@pytest.mark.parametrize("dimension", [2, 3])
def test_the_taylor_green_vortex_lies_in_one_shell(dimension: int) -> None:
    mesh = make_mesh(dimension)
    shell = round(math.sqrt(dimension))

    spectrum = energies(mesh, taylor_green_spectral(mesh))["spectrum"]

    energy = 0.25 if dimension == 2 else 0.125
    expected = torch.zeros_like(spectrum)
    expected[shell] = energy / shell_width(mesh)
    torch.testing.assert_close(spectrum, expected, rtol=TOLERANCE, atol=TOLERANCE)


@pytest.mark.parametrize("fixture", ["random", "taylor_green"])
@pytest.mark.parametrize("dimension", [2, 3])
def test_the_advection_budget_spectrum_sums_to_zero(
    dimension: int, fixture: str
) -> None:
    mesh, velocity = budget_velocity(dimension, fixture)

    advection = budget_spectra(mesh, velocity)["advection"]

    total = advection.sum(-1) * shell_width(mesh)
    assert_budget_close(total, torch.zeros_like(total), advection.abs().sum())


@pytest.mark.parametrize("fixture", ["random", "taylor_green"])
@pytest.mark.parametrize("dimension", [2, 3])
def test_the_diffusion_budget_spectrum_sums_to_minus_the_dissipation(
    dimension: int, fixture: str
) -> None:
    mesh, velocity = budget_velocity(dimension, fixture)

    diffusion = budget_spectra(mesh, velocity)["diffusion"]

    dissipation_rate = DissipationRate(Input("velocity"), VISCOSITY)
    dissipation = evaluate(dissipation_rate, mesh, velocity=velocity)
    total = diffusion.sum(-1) * shell_width(mesh)
    assert_budget_close(total, -dissipation, dissipation)


@pytest.mark.parametrize("fixture", ["random", "taylor_green"])
@pytest.mark.parametrize("dimension", [2, 3])
def test_the_budget_spectra_sum_to_the_rate_of_change_of_the_energy(
    dimension: int, fixture: str
) -> None:
    mesh, velocity = budget_velocity(dimension, fixture)
    tendency = tendency_spectral(mesh, navier_stokes(mesh), velocity)

    spectra = budget_spectra(mesh, velocity)

    rate = energy_rate(mesh, velocity, tendency)
    total = sum(spectra.values(), torch.zeros(())).sum(-1) * shell_width(mesh)
    assert_budget_close(total, rate, rate)


@pytest.mark.parametrize("fixture", ["random", "taylor_green"])
@pytest.mark.parametrize("dimension", [2, 3])
def test_the_flux_of_advection_vanishes_past_the_last_shell(
    dimension: int, fixture: str
) -> None:
    mesh, velocity = budget_velocity(dimension, fixture)
    advection = budget_spectra(mesh, velocity)["advection"]

    pi = spectral_flux(mesh, advection)

    assert_budget_close(pi[-1], torch.zeros_like(pi[-1]), advection.abs().sum())


@pytest.mark.parametrize("length", LENGTHS)
def test_the_flux_is_minus_the_cumulative_budget_spectrum(length: float) -> None:
    mesh = make_mesh(3, length)
    shells = Shells(mesh)
    budget = torch.randn(2, len(shells.wavenumbers), dtype=mesh.dtype)

    pi = spectral_flux(mesh, budget)

    expected = torch.zeros_like(budget)
    for shell in range(budget.shape[-1]):
        expected[:, shell] = -budget[:, : shell + 1].sum(-1) * shell_width(mesh)
    assert pi.dtype == budget.dtype
    torch.testing.assert_close(pi, expected, rtol=TOLERANCE, atol=TOLERANCE)


@pytest.mark.parametrize("dimension", [2, 3])
def test_advection_moves_the_energy_of_a_random_velocity_between_shells(
    dimension: int,
) -> None:
    mesh = make_mesh(dimension)
    velocity = velocity_spectral(mesh)
    advection = budget_spectra(mesh, velocity)["advection"]

    pi = spectral_flux(mesh, advection)

    assert advection.abs().max() > 1e3 * TOLERANCE
    assert pi.abs().max() > 1e3 * TOLERANCE


@pytest.mark.parametrize("dimension", DIMENSIONS)
def test_the_shell_integral_of_the_forcing_budget_spectrum_is_the_injection_rate(
    dimension: int,
) -> None:
    mesh = make_mesh(dimension, 3.0)
    shells = Shells(mesh)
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


@pytest.mark.parametrize("phase", [0.0, 1.0, math.pi / 2, math.pi])
def test_the_shell_integral_of_the_budget_spectrum_of_single_modes_is_known(
    phase: float,
) -> None:
    mesh = make_mesh(3)
    shells = Shells(mesh)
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
