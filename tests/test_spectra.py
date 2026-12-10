import math

import pytest
import torch

from specflow.equation import Equation
from specflow.graph.expressions import Capture
from specflow.graph.plan import Plan, evaluate
from specflow.graph.state import State
from specflow.mesh import Mesh
from specflow.numerics.elementwise import Absolute
from specflow.numerics.dealiasing import TwoThirdsProduct
from specflow.numerics.spectral import Project, ToPhysical, ToSpectral
from specflow.numerics.shells import ShellIntegral, ShellWavenumbers, SpectralFlux
from specflow.physics.energetics import (
    DissipationRate,
    Enstrophy,
    FluctuationKineticEnergy,
    Helicity,
    KineticEnergy,
    ReynoldsStress,
)
from specflow.physics.spectra import (
    BudgetSpectrum,
    EnergySpectrum,
    EnstrophyBudgetSpectrum,
    EnstrophySpectrum,
    HelicitySpectrum,
    ReynoldsStressSpectrum,
    VarianceSpectrum,
)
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
    return evaluate(Project(Capture("field", field_spectral)), mesh)


def taylor_green_spectral(mesh: Mesh) -> torch.Tensor:
    coordinates = mesh.coordinates()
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
        Diffusion(VISCOSITY),
        AdvectionDivergenceFormVector(
            TwoThirdsProduct, variable="velocity", velocity="velocity"
        ),
    ]
    return Equation("velocity", terms, projection=Project)


def budget_spectra(
    mesh: Mesh, velocity_spectral: torch.Tensor
) -> dict[str, torch.Tensor]:
    state = State(mesh, ["velocity"])
    velocity = state["velocity"]
    equation = navier_stokes(mesh)
    names = ("diffusion", "advection")
    budgets = {
        name: BudgetSpectrum(
            velocity, equation.contribution(term, state, state["time"])
        )
        for name, term in zip(names, equation.terms, strict=True)
    }
    values = state.populate({"velocity": velocity_spectral}, 0.0)
    return Plan(budgets, mesh, name="budget spectra").evaluate(values)


def energies(mesh: Mesh, velocity_spectral: torch.Tensor) -> dict[str, torch.Tensor]:
    velocity = Capture("velocity", velocity_spectral)
    requests = {
        "spectrum": EnergySpectrum(velocity),
        "energy": KineticEnergy(velocity),
        "fluctuation": FluctuationKineticEnergy(velocity),
    }
    return Plan(requests, mesh, name="energies").evaluate({})


def spectral_flux(mesh: Mesh, spectrum: torch.Tensor) -> torch.Tensor:
    return evaluate(SpectralFlux(Capture("spectrum", spectrum)), mesh)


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


@pytest.mark.parametrize("dimension", [2, 3])
def test_the_enstrophy_spectrum_of_a_random_velocity_sums_to_its_enstrophy(
    dimension: int,
) -> None:
    mesh = make_mesh(dimension)
    velocity = Capture("velocity", velocity_spectral(mesh))

    results = Plan(
        {
            "integral": ShellIntegral(EnstrophySpectrum(velocity)),
            "enstrophy": Enstrophy(velocity),
        },
        mesh,
        name="enstrophies",
    ).evaluate({})

    assert results["enstrophy"] > 0
    torch.testing.assert_close(
        results["integral"], results["enstrophy"], rtol=TOLERANCE, atol=0
    )


def test_the_enstrophy_budget_of_2d_advection_integrates_to_zero() -> None:
    mesh = make_mesh(2)
    state = State(mesh, ["velocity"])
    velocity = state["velocity"]
    advection = AdvectionDivergenceFormVector(
        TwoThirdsProduct, variable="velocity", velocity="velocity"
    )
    equation = Equation("velocity", [advection], projection=Project)
    budget = EnstrophyBudgetSpectrum(
        velocity, equation.contribution(advection, state, state["time"])
    )
    values = state.populate({"velocity": velocity_spectral(mesh)}, 0.0)

    results = Plan(
        {
            "integral": ShellIntegral(budget),
            "absolute": ShellIntegral(Absolute(budget)),
        },
        mesh,
        name="advection enstrophy budget",
    ).evaluate(values)

    assert results["absolute"] > 1e3 * TOLERANCE
    assert abs(results["integral"]) <= TOLERANCE * results["absolute"]


def test_the_taylor_green_vortex_lies_in_one_shell() -> None:
    mesh = make_mesh(3)
    shell = round(math.sqrt(3))

    spectrum = energies(mesh, taylor_green_spectral(mesh))["spectrum"]

    expected = torch.zeros_like(spectrum)
    expected[shell] = 0.125 / shell_width(mesh)
    torch.testing.assert_close(spectrum, expected, rtol=TOLERANCE, atol=TOLERANCE)


def test_the_helicity_of_an_abc_field_is_its_wavenumber_times_the_energy() -> None:
    integer = 2
    mesh = make_mesh(3)
    a, b, c = 1.0, 0.7, 0.4
    x, y, z = mesh.coordinates() * integer
    velocity_physical = torch.stack(
        [
            a * torch.sin(z) + c * torch.cos(y),
            b * torch.sin(x) + a * torch.cos(z),
            c * torch.sin(y) + b * torch.cos(x),
        ]
    )
    velocity = Capture("velocity", mesh.decomposition.to_spectral(velocity_physical))

    results = Plan(
        {
            "helicity": Helicity(velocity),
            "energy": KineticEnergy(velocity),
            "helicity_spectrum": HelicitySpectrum(velocity),
            "energy_spectrum": EnergySpectrum(velocity),
            "wavenumbers": ShellWavenumbers(),
        },
        mesh,
        name="helicities",
    ).evaluate({})

    assert results["energy"] > 0
    torch.testing.assert_close(
        results["helicity"], integer * results["energy"], rtol=TOLERANCE, atol=0
    )
    torch.testing.assert_close(
        results["helicity_spectrum"],
        results["wavenumbers"] * results["energy_spectrum"],
        rtol=TOLERANCE,
        atol=TOLERANCE,
    )
    assert results["helicity_spectrum"][integer] > 0


@pytest.mark.quick
def test_the_diffusion_budget_spectrum_sums_to_minus_the_dissipation() -> None:
    mesh = make_mesh(3)
    velocity = velocity_spectral(mesh)

    diffusion = budget_spectra(mesh, velocity)["diffusion"]

    dissipation_rate = DissipationRate(Capture("velocity", velocity), VISCOSITY)
    dissipation = evaluate(dissipation_rate, mesh)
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
    velocity = velocity_spectral(mesh, 2, seed=0)
    forcing = velocity_spectral(mesh, 2, seed=1)
    budget = BudgetSpectrum(Capture("velocity", velocity), Capture("forcing", forcing))

    rate = evaluate(ShellIntegral(budget), mesh)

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
    z = mesh.coordinates()[2]
    zero = torch.zeros_like(z)
    velocity_physical = torch.stack([1.5 * torch.cos(2 * z), zero, zero])
    forcing_physical = torch.stack([0.4 * torch.cos(2 * z + phase), zero, zero])
    velocity = Capture("velocity", mesh.decomposition.to_spectral(velocity_physical))
    forcing = Capture("forcing", mesh.decomposition.to_spectral(forcing_physical))

    rate = evaluate(ShellIntegral(BudgetSpectrum(velocity, forcing)), mesh)

    expected = 0.5 * 1.5 * 0.4 * math.cos(phase)
    assert rate.item() == pytest.approx(expected, rel=1e-14, abs=1e-15)


@pytest.mark.parametrize("dimension", [2, 3])
def test_the_reynolds_stresses_have_the_energies_as_their_trace(
    dimension: int,
) -> None:
    mesh = make_mesh(dimension, 3.0)
    velocity = Capture("velocity", velocity_spectral(mesh))
    requests = {
        "stress": ReynoldsStress(velocity),
        "stress_spectrum": ReynoldsStressSpectrum(velocity),
        "spectrum": EnergySpectrum(velocity),
        "fluctuation": FluctuationKineticEnergy(velocity),
    }

    results = Plan(requests, mesh, name="reynolds stresses").evaluate({})

    stress_trace = torch.diagonal(results["stress"], dim1=0, dim2=1).sum(-1)
    torch.testing.assert_close(
        stress_trace, 2 * results["fluctuation"], rtol=TOLERANCE, atol=0
    )
    spectrum_trace = torch.diagonal(results["stress_spectrum"], dim1=0, dim2=1)
    assert results["spectrum"][0] > 0
    torch.testing.assert_close(
        spectrum_trace.sum(-1),
        2 * results["spectrum"],
        rtol=TOLERANCE,
        atol=TOLERANCE,
    )


@pytest.mark.parametrize("dimension", [2, 3])
def test_the_variance_spectrum_of_a_field_without_nyquist_content_sums_to_its_variance(
    dimension: int,
) -> None:
    mesh = make_mesh(dimension, 3.0)
    generator = torch.Generator().manual_seed(0)
    noise_physical = torch.randn(
        mesh.physical_shape, generator=generator, dtype=mesh.dtype
    )
    noise = Capture("noise", 0.3 + noise_physical)
    field_physical = evaluate(ToPhysical(ToSpectral(noise)), mesh)
    field = Capture("field", field_physical)

    integral = evaluate(ShellIntegral(VarianceSpectrum(field)), mesh)

    variance = (field_physical - field_physical.mean()).square().mean()
    assert variance > 0
    torch.testing.assert_close(integral, variance, rtol=TOLERANCE, atol=0)
