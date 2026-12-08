import math

import pytest
import torch

from specflow.equation import Equation
from specflow.graph.expressions import Input
from specflow.graph.plan import Plan, evaluate
from specflow.mesh import Mesh
from specflow.numerics.dealiasing import TwoThirdsDealiasing
from specflow.numerics.operations import Divergence, Project
from specflow.numerics.shells import Shells, ShellIntegral
from specflow.physics.energetics import KineticEnergy
from specflow.physics.spectra import BudgetSpectrum, EnergySpectrum
from specflow.terms import (
    AdvectionDivergenceFormVector,
    Diffusion,
    ForcingOrnsteinUhlenbeck,
)

POINTS = 16
TOLERANCE = 1e-14
DIMENSIONS = [2, 3]
LENGTHS = [2 * math.pi, 3.0]
CORRELATION_TIME = 0.5
AMPLITUDE = 0.7
FORCED_SHELLS = 2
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


def make_forcing(mesh: Mesh, seed: int = SEED) -> ForcingOrnsteinUhlenbeck:
    forcing = ForcingOrnsteinUhlenbeck(
        mesh,
        CORRELATION_TIME,
        AMPLITUDE,
        largest_wavenumber(mesh),
        seed,
        name="forcing",
    )
    forcing.stochastic_process.start()
    return forcing


def forced_modes(mesh: Mesh) -> torch.Tensor:
    magnitudes = mesh.wavenumbers_squared.sqrt()
    limit = largest_wavenumber(mesh) * (1 + 1e-10)
    return (magnitudes > 0).logical_and_(magnitudes <= limit)


def random_velocity_spectral(mesh: Mesh, seed: int = 0) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    shape = (mesh.dimension, *mesh.physical_shape)
    field_physical = torch.randn(shape, generator=generator, dtype=mesh.dtype)
    field_spectral = mesh.decomposition.to_spectral(field_physical)
    integers_squared = mesh.integer_wavenumbers.square().sum(dim=0).to(mesh.dtype)
    field_spectral.mul_(integers_squared < (mesh.points / 3) ** 2)
    return evaluate(Project(Input("field")), mesh, field=field_spectral)


def forced_navier_stokes(mesh: Mesh, forcing: ForcingOrnsteinUhlenbeck) -> Equation:
    terms = [
        Diffusion(VISCOSITY),
        AdvectionDivergenceFormVector(
            TwoThirdsDealiasing(mesh), variable="velocity", velocity="velocity"
        ),
        forcing,
    ]
    return Equation("velocity", terms, projection=Project)


def contribution(mesh: Mesh, forcing: ForcingOrnsteinUhlenbeck) -> torch.Tensor:
    expression = forcing.contribution({}, Input("time"))
    return evaluate(expression, mesh, forcing=forcing.stochastic_process.values)


@pytest.mark.parametrize("length", LENGTHS)
@pytest.mark.parametrize("dimension", DIMENSIONS)
def test_the_contribution_is_zero_outside_the_forced_modes(
    dimension: int, length: float
) -> None:
    mesh = make_mesh(dimension, length)
    forced = forced_modes(mesh)

    forcing_spectral = contribution(mesh, make_forcing(mesh))

    assert forcing_spectral.shape == (dimension, *mesh.spectral_shape)
    assert forcing_spectral.dtype == mesh.complex_dtype
    outside = forcing_spectral[:, ~forced]
    assert torch.equal(outside, torch.zeros_like(outside))
    assert bool((forcing_spectral[:, forced].abs().sum(dim=0) > 0).all().item())


@pytest.mark.parametrize("length", LENGTHS)
@pytest.mark.parametrize("dimension", DIMENSIONS)
def test_the_contribution_is_solenoidal_and_real(dimension: int, length: float) -> None:
    mesh = make_mesh(dimension, length)
    forcing = make_forcing(mesh)
    forcing.stochastic_process.advance(0.1)

    forcing_spectral = contribution(mesh, forcing)

    scale = float(forcing_spectral.abs().max().item())
    field = Input("field")
    divergence_spectral = evaluate(Divergence(field), mesh, field=forcing_spectral)
    assert float(divergence_spectral.abs().max().item()) <= TOLERANCE * scale
    projected_spectral = evaluate(Project(field), mesh, field=forcing_spectral)
    torch.testing.assert_close(
        projected_spectral, forcing_spectral, rtol=0, atol=TOLERANCE * scale
    )
    forcing_physical = mesh.decomposition.to_physical(forcing_spectral)
    roundtrip_spectral = mesh.decomposition.to_spectral(forcing_physical)
    torch.testing.assert_close(
        roundtrip_spectral, forcing_spectral, rtol=0, atol=TOLERANCE * scale
    )


@pytest.mark.parametrize("dimension", DIMENSIONS)
def test_the_budget_spectrum_is_zero_on_every_shell_without_a_forced_mode(
    dimension: int,
) -> None:
    mesh = make_mesh(dimension)
    shells = Shells()
    velocity_spectral = random_velocity_spectral(mesh)

    budget = evaluate(
        BudgetSpectrum(Input("velocity"), Input("forcing"), shells),
        mesh,
        velocity=velocity_spectral,
        forcing=contribution(mesh, make_forcing(mesh)),
    )

    forced = forced_modes(mesh)
    for shell in range(len(shells.centres(mesh))):
        if bool(forced.logical_and(shells.indices(mesh) == shell).any().item()):
            assert 1 <= shell <= FORCED_SHELLS
            assert budget[shell].item() != 0.0
        else:
            assert budget[shell].item() == 0.0


def test_the_budget_spectra_sum_to_the_rate_of_change_of_the_energy_spectrum() -> None:
    mesh = make_mesh(3)
    shells = Shells()
    velocity_spectral = random_velocity_spectral(mesh)
    forcing = make_forcing(mesh)
    forcing.stochastic_process.advance(0.1)
    equation = forced_navier_stokes(mesh, forcing)
    velocity = Input("velocity")
    state, time = {"velocity": velocity}, Input("time")
    nonlinear = equation.nonlinear_tendency(state, time)
    tendency = nonlinear + equation.linear_operator() * velocity
    inputs = {
        "velocity": velocity_spectral,
        "forcing": forcing.stochastic_process.values,
    }

    names = ("diffusion", "advection", "forcing")
    budgets = {
        name: BudgetSpectrum(velocity, equation.contribution(term, state, time), shells)
        for name, term in zip(names, equation.terms, strict=True)
    }
    results = Plan(budgets, mesh, name="budget spectra").evaluate(**inputs)
    spectra = list(results.values())

    forward = EnergySpectrum(velocity + tendency, shells)
    backward = EnergySpectrum(velocity - tendency, shells)
    rate = evaluate((forward - backward) / 2, mesh, **inputs)
    total = torch.stack(spectra).sum(dim=0)
    atol = TOLERANCE * float(rate.abs().max().item())
    torch.testing.assert_close(total, rate, rtol=0, atol=atol)
    assert float(spectra[2].abs().max().item()) > 0


@pytest.mark.parametrize("time_step", [None, 0.01, 0.5, 5.0])
@pytest.mark.parametrize("dimension", DIMENSIONS)
def test_the_steady_mean_square_force_is_the_amplitude_squared(
    dimension: int, time_step: float | None
) -> None:
    mesh = make_mesh(dimension, points=8)
    draws = 400
    samples = torch.empty(draws, dtype=mesh.dtype)

    for seed in range(draws):
        forcing = make_forcing(mesh, seed)
        if time_step is not None:
            forcing.stochastic_process.advance(time_step)
        force = Input("force")
        energy = evaluate(KineticEnergy(force), mesh, force=contribution(mesh, forcing))
        samples[seed] = 2 * energy

    error = samples.std() / math.sqrt(draws)
    assert abs(samples.mean().item() - AMPLITUDE**2) <= 3 * error.item()


@pytest.mark.parametrize("substeps", [1, 2, 5])
def test_the_lag_correlation_is_exact_whatever_the_time_step(substeps: int) -> None:
    mesh = make_mesh(3, points=8)
    shells = Shells()
    lag = 0.4
    draws = 400
    samples = torch.empty(draws, dtype=mesh.dtype)

    for seed in range(draws):
        forcing = make_forcing(mesh, seed)
        before = contribution(mesh, forcing)
        for _ in range(substeps):
            forcing.stochastic_process.advance(lag / substeps)
        after = contribution(mesh, forcing)
        budget = BudgetSpectrum(Input("before"), Input("after"), shells)
        rate = evaluate(ShellIntegral(budget, shells), mesh, before=before, after=after)
        samples[seed] = rate / AMPLITUDE**2

    error = samples.std() / math.sqrt(draws)
    expected = math.exp(-lag / CORRELATION_TIME)
    assert abs(samples.mean().item() - expected) <= 3 * error.item()
