import math
from pathlib import Path

import h5py
import pytest
import torch

from specflow.dealiasing import TwoThirdsDealiasing
from specflow.decomposition import SerialDecomposition
from specflow.equation import Equation
from specflow.integrators import IFRK4, CFLTimeStep
from specflow.mesh import Mesh
from specflow.outputs import Outputs, Snapshot, StatePlacement, load_snapshot
from specflow.processing import diagnostics
from specflow.processing.spectra import Shells, budget_spectrum, energy_spectrum
from specflow.simulation import Simulation
from specflow.stochastic import StochasticProcess
from specflow.terms import Diffusion, DivergenceAdvection, OrnsteinUhlenbeckForcing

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
    decomposition = SerialDecomposition(points, dimension)
    return Mesh(points, length, dimension, decomposition, dtype=dtype, device=device)


def largest_wavenumber(mesh: Mesh) -> float:
    return FORCED_SHELLS * 2 * math.pi / mesh.length


def make_forcing(mesh: Mesh, seed: int = SEED) -> OrnsteinUhlenbeckForcing:
    return OrnsteinUhlenbeckForcing(
        mesh, CORRELATION_TIME, AMPLITUDE, largest_wavenumber(mesh), seed
    )


def forced_modes(mesh: Mesh) -> torch.Tensor:
    magnitudes = mesh.wavenumbers_squared.sqrt()
    limit = largest_wavenumber(mesh) * (1 + 1e-10)
    return (magnitudes > 0).logical_and_(magnitudes <= limit)


def random_velocity_spectral(mesh: Mesh, seed: int = 0) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    shape = (mesh.dimension, *mesh.physical_shape)
    field_physical = torch.randn(shape, generator=generator, dtype=mesh.dtype)
    field_spectral = mesh.decomposition.to_spectral(field_physical)
    integers_squared = mesh.wavenumbers_squared * (mesh.length / (2 * math.pi)) ** 2
    field_spectral.mul_(integers_squared < (mesh.points / 3) ** 2)
    return mesh.project(field_spectral)


def forced_navier_stokes(mesh: Mesh, forcing: OrnsteinUhlenbeckForcing) -> Equation:
    terms = [
        Diffusion(mesh, "velocity", VISCOSITY, components=(mesh.dimension,)),
        DivergenceAdvection(mesh, TwoThirdsDealiasing(mesh), "velocity"),
        forcing,
    ]
    return Equation("momentum", "velocity", terms, projection=mesh.project)


def contribution(forcing: OrnsteinUhlenbeckForcing, time: float = 0.0) -> torch.Tensor:
    return forcing.contribution({}, time)


def process(forcing: OrnsteinUhlenbeckForcing) -> StochasticProcess:
    (only,) = forcing.stochastic_processes
    return only


def test_the_forcing_reads_nothing_and_one_process_named_after_it() -> None:
    forcing = make_forcing(make_mesh())

    assert forcing.name == "forcing"
    assert dict(forcing.reads) == {}
    assert process(forcing).name == "forcing"


@pytest.mark.parametrize("length", LENGTHS)
@pytest.mark.parametrize("dimension", DIMENSIONS)
def test_the_contribution_is_zero_outside_the_forced_modes(
    dimension: int, length: float
) -> None:
    mesh = make_mesh(dimension, length)
    forced = forced_modes(mesh)

    forcing_spectral = contribution(make_forcing(mesh))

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
    process(forcing).advance(0.1)

    forcing_spectral = contribution(forcing)

    scale = float(forcing_spectral.abs().max().item())
    divergence_spectral = mesh.divergence(forcing_spectral)
    assert float(divergence_spectral.abs().max().item()) <= TOLERANCE * scale
    torch.testing.assert_close(
        mesh.project(forcing_spectral), forcing_spectral, rtol=0, atol=TOLERANCE * scale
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
    shells = Shells(mesh)
    velocity_spectral = random_velocity_spectral(mesh)

    budget = budget_spectrum(
        shells, velocity_spectral, contribution(make_forcing(mesh))
    )

    forced = forced_modes(mesh)
    for shell in range(len(shells.wavenumbers)):
        if bool(forced.logical_and(shells.indices == shell).any().item()):
            assert 1 <= shell <= FORCED_SHELLS
            assert budget[shell].item() != 0.0
        else:
            assert budget[shell].item() == 0.0


def test_the_budget_spectra_sum_to_the_rate_of_change_of_the_energy_spectrum() -> None:
    mesh = make_mesh(3)
    shells = Shells(mesh)
    velocity_spectral = random_velocity_spectral(mesh)
    forcing = make_forcing(mesh)
    process(forcing).advance(0.1)
    equation = forced_navier_stokes(mesh, forcing)
    state = {"velocity": velocity_spectral}
    tendency_spectral = torch.full_like(velocity_spectral, math.nan)
    equation.nonlinear_tendency(state, 0.0, tendency_spectral)
    tendency_spectral.add_(equation.linear_multiplier * velocity_spectral)

    spectra = [
        budget_spectrum(shells, velocity_spectral, contribution_spectral)
        for contribution_spectral in equation.contributions(state, 0.0).values()
    ]

    forward = energy_spectrum(shells, velocity_spectral + tendency_spectral)
    backward = energy_spectrum(shells, velocity_spectral - tendency_spectral)
    rate = (forward - backward) / 2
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
            process(forcing).advance(time_step)
        samples[seed] = 2 * diagnostics.kinetic_energy(mesh, contribution(forcing))

    error = samples.std() / math.sqrt(draws)
    assert abs(samples.mean().item() - AMPLITUDE**2) <= 3 * error.item()


def test_the_contribution_is_frozen_over_the_stages_of_a_step() -> None:
    forcing = make_forcing(make_mesh())

    first = contribution(forcing, 0.0).clone()
    again = contribution(forcing, 0.3).clone()
    process(forcing).advance(0.1)
    advanced = contribution(forcing, 0.3)

    assert torch.equal(again, first)
    assert not torch.equal(advanced, first)


@pytest.mark.parametrize("dimension", DIMENSIONS)
def test_the_process_holds_two_real_values_per_component_of_each_forced_mode(
    dimension: int,
) -> None:
    mesh = make_mesh(dimension, dtype=torch.float32)
    forcing = make_forcing(mesh)

    values = process(forcing).values

    assert values.numel() == 2 * dimension * int(forced_modes(mesh).sum().item())
    assert values.dtype == torch.float32
    assert values.device.type == "cpu"
    assert contribution(forcing).dtype == torch.complex64


@pytest.mark.parametrize("substeps", [1, 2, 5])
def test_the_lag_correlation_is_exact_whatever_the_time_step(substeps: int) -> None:
    mesh = make_mesh(3, points=8)
    lag = 0.4
    draws = 400
    samples = torch.empty(draws, dtype=mesh.dtype)

    for seed in range(draws):
        forcing = make_forcing(mesh, seed)
        before = contribution(forcing).clone()
        for _ in range(substeps):
            process(forcing).advance(lag / substeps)
        after = contribution(forcing)
        samples[seed] = diagnostics.injection_rate(mesh, before, after) / AMPLITUDE**2

    error = samples.std() / math.sqrt(draws)
    expected = math.exp(-lag / CORRELATION_TIME)
    assert abs(samples.mean().item() - expected) <= 3 * error.item()


def test_starting_the_process_restarts_the_contribution() -> None:
    forcing = make_forcing(make_mesh())
    initial = contribution(forcing).clone()
    process(forcing).advance(0.1)

    process(forcing).start()

    assert torch.equal(contribution(forcing), initial)


def test_resuming_the_process_continues_the_contribution_of_another_forcing() -> None:
    mesh = make_mesh()
    source = make_forcing(mesh)
    process(source).advance(0.1)
    target = make_forcing(mesh, seed=SEED + 1)

    process(target).resume(process(source).saved)
    process(source).advance(0.2)
    process(target).advance(0.2)

    assert torch.equal(contribution(target), contribution(source))


def snapshots(directory: Path, mesh: Mesh) -> list[Snapshot]:
    paths = sorted(directory.glob("snapshot_*.h5"))
    return [load_snapshot(path, mesh) for path in paths if holds_state(path)]


def holds_state(path: Path) -> bool:
    with h5py.File(path, "r") as snapshot:
        return "state" in snapshot


def make_simulation(
    mesh: Mesh, path: Path, state: StatePlacement = "every"
) -> Simulation:
    equation = forced_navier_stokes(mesh, make_forcing(mesh))
    controller = CFLTimeStep(mesh, "velocity", 0.5, 0.01)
    outputs = Outputs(path, 0.1, state=state)
    return Simulation(mesh, [equation], IFRK4(controller), outputs)


@pytest.mark.parametrize("state", ["every", "final"])
def test_a_resumed_forced_run_reproduces_the_uninterrupted_one(
    tmp_path: Path, state: StatePlacement
) -> None:
    mesh = make_mesh(3, points=8)
    initial = {"velocity": random_velocity_spectral(mesh)}
    make_simulation(mesh, tmp_path / "whole", state).run(initial, 0.3)
    make_simulation(mesh, tmp_path / "split", state).run(initial, 0.1)

    final = make_simulation(mesh, tmp_path / "split", state).resume(0.3)

    whole = snapshots(tmp_path / "whole", mesh)
    split = snapshots(tmp_path / "split", mesh)
    assert len(whole) == (4 if state == "every" else 1)
    assert len(split) == (4 if state == "every" else 2)
    assert whole[-1].step > 4
    assert [(s.time, s.step, s.time_step) for s in split[-len(whole) :]] == [
        (s.time, s.step, s.time_step) for s in whole
    ]
    assert torch.equal(final["velocity"], whole[-1].state["velocity"])
    for one, other in zip(split[-len(whole) :], whole, strict=True):
        stored = other.stochastic_processes["forcing"]
        assert stored.keys() == {"values", "generator"}
        for key, tensor in stored.items():
            assert torch.equal(one.stochastic_processes["forcing"][key], tensor)


@pytest.mark.gpu
def test_the_same_seed_gives_the_same_contribution_on_cpu_and_gpu() -> None:
    cpu_forcing = make_forcing(make_mesh())
    gpu_forcing = make_forcing(make_mesh(device=torch.device("cuda")))

    for time_step in [0.05, 0.2, 0.01]:
        process(cpu_forcing).advance(time_step)
        process(gpu_forcing).advance(time_step)

    for key, tensor in process(cpu_forcing).saved.items():
        assert torch.equal(process(gpu_forcing).saved[key], tensor)
    gpu_spectral = contribution(gpu_forcing)
    assert gpu_spectral.device.type == "cuda"
    assert torch.equal(gpu_spectral.cpu(), contribution(cpu_forcing))


@pytest.mark.parametrize("fraction", [0.0, 0.5, 0.99])
def test_a_largest_wavenumber_forcing_no_mode_raises(fraction: float) -> None:
    mesh = make_mesh()

    with pytest.raises(ValueError, match="no mode"):
        OrnsteinUhlenbeckForcing(mesh, CORRELATION_TIME, AMPLITUDE, fraction, SEED)


def test_a_largest_wavenumber_reaching_the_nyquist_modes_raises() -> None:
    mesh = make_mesh(points=8)

    with pytest.raises(ValueError, match="Nyquist"):
        OrnsteinUhlenbeckForcing(mesh, CORRELATION_TIME, AMPLITUDE, 4.0, SEED)


def test_a_1d_mesh_raises() -> None:
    mesh = make_mesh(1)

    with pytest.raises(ValueError, match="1D"):
        OrnsteinUhlenbeckForcing(mesh, CORRELATION_TIME, AMPLITUDE, 2.0, SEED)


@pytest.mark.parametrize("correlation_time", [0.0, -1.0, math.inf, math.nan])
def test_a_correlation_time_not_positive_and_finite_raises(
    correlation_time: float,
) -> None:
    with pytest.raises(ValueError, match="correlation time"):
        OrnsteinUhlenbeckForcing(make_mesh(), correlation_time, AMPLITUDE, 2.0, SEED)


@pytest.mark.parametrize("amplitude", [-0.1, math.inf, math.nan])
def test_an_amplitude_not_non_negative_and_finite_raises(amplitude: float) -> None:
    with pytest.raises(ValueError, match="amplitude"):
        OrnsteinUhlenbeckForcing(make_mesh(), CORRELATION_TIME, amplitude, 2.0, SEED)


def test_a_zero_amplitude_gives_a_zero_contribution() -> None:
    mesh = make_mesh()
    forcing = OrnsteinUhlenbeckForcing(mesh, CORRELATION_TIME, 0.0, 2.0, SEED)
    process(forcing).advance(0.1)

    forcing_spectral = contribution(forcing)

    assert torch.equal(forcing_spectral, torch.zeros_like(forcing_spectral))
