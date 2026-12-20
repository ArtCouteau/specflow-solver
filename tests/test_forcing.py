import math

import pytest
import torch

from specflow.equation import Equation
from specflow.graph.expressions import Capture
from specflow.graph.plan import Plan, evaluate
from specflow.graph.state import State
from specflow.mesh import Mesh
from specflow.numerics.dealiasing import TwoThirdsRule
from specflow.numerics.spectral import Divergence, Project
from specflow.numerics.shells import ShellIntegral
from specflow.physics.energetics import (
    EnstrophyRate,
    KineticEnergy,
    KineticEnergyRate,
)
from specflow.physics.spectra import (
    BudgetSpectrum,
    EnergySpectrum,
    EnstrophyBudgetSpectrum,
)
from specflow.terms import (
    AdvectionDivergenceFormVector,
    Diffusion,
    ForcingOrnsteinUhlenbeck,
)

POINTS = 16
TOLERANCE = 1e-14
DIMENSIONS = [2, 3]
CORRELATION_TIME = 0.5
AMPLITUDE = 0.7
FORCED_SHELLS = 2
INNER_SHELLS = [0, 1]
SEED = 3
VISCOSITY = 0.05


def make_mesh(
    dimension: int = 3,
    length: float = 2 * math.pi,
    points: int = POINTS,
    device: torch.device = torch.device("cpu"),
    dtype: torch.dtype = torch.float64,
) -> Mesh:
    return Mesh(points, length, dimension, dtype=dtype, device=device)


def largest_wavenumber(mesh: Mesh) -> float:
    return FORCED_SHELLS * 2 * math.pi / mesh.length


def smallest_wavenumber(mesh: Mesh, inner_shells: int) -> float:
    return inner_shells * 2 * math.pi / mesh.length


def make_forcing(
    mesh: Mesh, seed: int = SEED, inner_shells: int = 0
) -> ForcingOrnsteinUhlenbeck:
    forcing = ForcingOrnsteinUhlenbeck(
        mesh,
        CORRELATION_TIME,
        AMPLITUDE,
        largest_wavenumber(mesh),
        seed,
        name="forcing",
        smallest_wavenumber=smallest_wavenumber(mesh, inner_shells),
    )
    forcing.stochastic_process.start()
    return forcing


def forced_modes(mesh: Mesh, inner_shells: int) -> torch.Tensor:
    magnitudes = mesh.wavenumbers_squared.sqrt()
    inner = smallest_wavenumber(mesh, inner_shells) * (1 + 1e-10)
    outer = largest_wavenumber(mesh) * (1 + 1e-10)
    return (magnitudes > inner).logical_and_(magnitudes <= outer)


def random_velocity_spectral(mesh: Mesh, seed: int = 0) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    shape = (mesh.dimension, *mesh.physical_shape)
    field_physical = torch.randn(shape, generator=generator, dtype=mesh.dtype)
    field_spectral = mesh.decomposition.to_spectral(field_physical)
    integers_squared = mesh.integer_wavenumbers.square().sum(dim=0).to(mesh.dtype)
    field_spectral.mul_(integers_squared < (mesh.points / 3) ** 2)
    return evaluate(Project(Capture("field", field_spectral)), mesh)


def forced_navier_stokes(mesh: Mesh, forcing: ForcingOrnsteinUhlenbeck) -> Equation:
    terms = [
        Diffusion(VISCOSITY),
        AdvectionDivergenceFormVector(
            TwoThirdsRule, variable="velocity", velocity="velocity"
        ),
        forcing,
    ]
    return Equation("velocity", terms, projection=Project)


def contribution(mesh: Mesh, forcing: ForcingOrnsteinUhlenbeck) -> torch.Tensor:
    expression = forcing.contribution({}, State(mesh, [])["time"])
    return evaluate(expression, mesh)


@pytest.mark.parametrize("inner_shells", INNER_SHELLS)
@pytest.mark.parametrize("dimension", DIMENSIONS)
def test_the_contribution_is_zero_outside_the_forced_modes(
    dimension: int, inner_shells: int
) -> None:
    length = 3.0
    mesh = make_mesh(dimension, length)
    forced = forced_modes(mesh, inner_shells)

    forcing_spectral = contribution(mesh, make_forcing(mesh, SEED, inner_shells))

    assert forcing_spectral.shape == (dimension, *mesh.spectral_shape)
    assert forcing_spectral.dtype == mesh.complex_dtype
    outside = forcing_spectral[:, ~forced]
    assert torch.equal(outside, torch.zeros_like(outside))
    assert bool((forcing_spectral[:, forced].abs().sum(dim=0) > 0).all().item())


@pytest.mark.parametrize("inner_shells", INNER_SHELLS)
@pytest.mark.parametrize("dimension", DIMENSIONS)
def test_the_contribution_is_solenoidal_and_real(
    dimension: int, inner_shells: int
) -> None:
    length = 3.0
    mesh = make_mesh(dimension, length)
    forcing = make_forcing(mesh, SEED, inner_shells)
    forcing.stochastic_process.advance(0.1)

    forcing_spectral = contribution(mesh, forcing)

    scale = float(forcing_spectral.abs().max().item())
    field = Capture("field", forcing_spectral)
    divergence_spectral = evaluate(Divergence(field), mesh)
    assert float(divergence_spectral.abs().max().item()) <= TOLERANCE * scale
    projected_spectral = evaluate(Project(field), mesh)
    torch.testing.assert_close(
        projected_spectral, forcing_spectral, rtol=0, atol=TOLERANCE * scale
    )
    forcing_physical = mesh.decomposition.to_physical(forcing_spectral)
    roundtrip_spectral = mesh.decomposition.to_spectral(forcing_physical)
    torch.testing.assert_close(
        roundtrip_spectral, forcing_spectral, rtol=0, atol=TOLERANCE * scale
    )


def test_the_budget_spectra_sum_to_the_rate_of_change_of_the_energy_spectrum() -> None:
    mesh = make_mesh(3)
    velocity_spectral = random_velocity_spectral(mesh)
    forcing = make_forcing(mesh)
    forcing.stochastic_process.advance(0.1)
    equation = forced_navier_stokes(mesh, forcing)
    state = State(mesh, ["velocity"])
    values = state.populate({"velocity": velocity_spectral}, 0.0)
    velocity, time = state["velocity"], state["time"]
    nonlinear = equation.nonlinear_tendency(state, time)
    tendency = nonlinear + equation.linear_operator() * velocity

    names = ("diffusion", "advection", "forcing")
    budgets = {
        name: BudgetSpectrum(velocity, equation.contribution(term, state, time))
        for name, term in zip(names, equation.terms, strict=True)
    }
    results = Plan(budgets, mesh, name="budget spectra").evaluate(values)
    spectra = list(results.values())

    forward = EnergySpectrum(velocity + tendency)
    backward = EnergySpectrum(velocity - tendency)
    rate = evaluate((forward - backward) / 2, mesh, values)
    total = torch.stack(spectra).sum(dim=0)
    atol = TOLERANCE * float(rate.abs().max().item())
    torch.testing.assert_close(total, rate, rtol=0, atol=atol)
    assert float(spectra[2].abs().max().item()) > 0


@pytest.mark.quick
def test_the_budget_spectra_sum_to_the_kinetic_energy_rate_of_the_tendency() -> None:
    mesh = make_mesh(3)
    velocity_spectral = random_velocity_spectral(mesh)
    forcing = make_forcing(mesh)
    forcing.stochastic_process.advance(0.1)
    equation = forced_navier_stokes(mesh, forcing)
    state = State(mesh, ["velocity"])
    values = state.populate({"velocity": velocity_spectral}, 0.0)
    velocity, time = state["velocity"], state["time"]

    budgets = {
        f"term_{index}": ShellIntegral(
            BudgetSpectrum(velocity, equation.contribution(term, state, time))
        )
        for index, term in enumerate(equation.terms)
    }
    results = Plan(budgets, mesh, name="budget integrals").evaluate(values)
    rate = evaluate(
        KineticEnergyRate(velocity, equation.tendency(state, time)), mesh, values
    )

    total = torch.stack(list(results.values())).sum(dim=0)
    assert abs(rate.item()) > 0
    torch.testing.assert_close(total, rate, rtol=0, atol=TOLERANCE * abs(rate.item()))


def test_the_enstrophy_budget_spectra_sum_to_the_enstrophy_rate_of_the_tendency() -> (
    None
):
    mesh = make_mesh(3)
    forcing = make_forcing(mesh)
    forcing.stochastic_process.advance(0.1)
    equation = forced_navier_stokes(mesh, forcing)
    state = State(mesh, ["velocity"])
    values = state.populate({"velocity": random_velocity_spectral(mesh)}, 0.0)
    velocity, time = state["velocity"], state["time"]

    budgets = {
        f"term_{index}": ShellIntegral(
            EnstrophyBudgetSpectrum(velocity, equation.contribution(term, state, time))
        )
        for index, term in enumerate(equation.terms)
    }
    results = Plan(budgets, mesh, name="enstrophy budget integrals").evaluate(values)
    rate = evaluate(
        EnstrophyRate(velocity, equation.tendency(state, time)), mesh, values
    )

    total = torch.stack(list(results.values())).sum(dim=0)
    assert abs(rate.item()) > 0
    torch.testing.assert_close(total, rate, rtol=0, atol=TOLERANCE * abs(rate.item()))


@pytest.mark.parametrize("inner_shells", INNER_SHELLS)
@pytest.mark.parametrize("dimension", DIMENSIONS)
def test_the_steady_mean_square_force_is_the_amplitude_squared(
    dimension: int, inner_shells: int
) -> None:
    mesh = make_mesh(dimension, points=8)
    draws = 400
    samples = torch.empty(draws, dtype=mesh.dtype)

    for seed in range(draws):
        forcing = make_forcing(mesh, seed, inner_shells)
        forcing.stochastic_process.advance(0.5)
        force = Capture("force", contribution(mesh, forcing))
        energy = evaluate(KineticEnergy(force), mesh)
        samples[seed] = 2 * energy

    error = samples.std() / math.sqrt(draws)
    assert abs(samples.mean().item() - AMPLITUDE**2) <= 3 * error.item()


def test_the_lag_correlation_of_the_force_decays_over_the_correlation_time() -> None:
    mesh = make_mesh(3, points=8)
    lag = 0.4
    draws = 400
    samples = torch.empty(draws, dtype=mesh.dtype)

    for seed in range(draws):
        forcing = make_forcing(mesh, seed)
        before = contribution(mesh, forcing)
        forcing.stochastic_process.advance(lag)
        after = contribution(mesh, forcing)
        budget = BudgetSpectrum(Capture("before", before), Capture("after", after))
        rate = evaluate(ShellIntegral(budget), mesh)
        samples[seed] = rate / AMPLITUDE**2

    error = samples.std() / math.sqrt(draws)
    expected = math.exp(-lag / CORRELATION_TIME)
    assert abs(samples.mean().item() - expected) <= 3 * error.item()
