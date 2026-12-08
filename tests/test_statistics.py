import math
from collections.abc import Iterable
from pathlib import Path

import pytest
import torch

from specflow.equation import Equation
from specflow.graph.expressions import Expression, Leaf
from specflow.graph.plan import Plan
from specflow.graph.state import State
from specflow.integrators import IFRK4, FixedTimeStep
from specflow.mesh import Mesh
from specflow.outputs import Outputs, TimeSeries
from specflow.physics import flows
from specflow.physics.energetics import DissipationRate, KineticEnergy
from specflow.physics.spectra import EnergySpectrum
from specflow.processing.statistics import read_window_statistic, window_statistic
from specflow.simulation import Simulation
from specflow.snapshots import snapshots
from specflow.terms import Diffusion

POINTS = 16
LENGTH = 2 * math.pi
VISCOSITY = 0.5
AMPLITUDES = {1: 1.0, 2: -0.5, 3: 0.25}
TIME_STEP = 0.1
INTERVAL = 0.25
COMPONENTS = 4096
NAMES = ("energy", "spectrum", "dissipation")

TIME_SERIES = "energies"


def make_mesh() -> Mesh:
    return Mesh(POINTS, LENGTH, 1)


def energy_requests(velocity: Leaf) -> dict[str, Expression]:
    return {
        "energy": KineticEnergy(velocity),
        "spectrum": EnergySpectrum(velocity),
        "dissipation": DissipationRate(velocity, VISCOSITY),
    }


def exact_spectral(mesh: Mesh, time: float) -> torch.Tensor:
    solution_physical = flows.diffusion_1d_physical(mesh, AMPLITUDES, VISCOSITY, time)
    return mesh.decomposition.to_spectral(solution_physical.unsqueeze(0))


def exact_energy(time: float) -> float:
    return sum(
        0.25 * amplitude**2 * math.exp(-2 * VISCOSITY * integer**2 * time)
        for integer, amplitude in AMPLITUDES.items()
    )


def exact_dissipation(time: float) -> float:
    return sum(
        0.5
        * VISCOSITY
        * (integer * amplitude) ** 2
        * math.exp(-2 * VISCOSITY * integer**2 * time)
        for integer, amplitude in AMPLITUDES.items()
    )


def exact_spectrum(time: float) -> torch.Tensor:
    spectrum = torch.zeros(POINTS // 2 + 1, dtype=torch.float64)
    for integer, amplitude in AMPLITUDES.items():
        spectrum[integer] = (
            0.25 * amplitude**2 * math.exp(-2 * VISCOSITY * integer**2 * time)
        )
    return spectrum


def run(
    mesh: Mesh,
    directory: Path,
    end: float,
    source: str | None = None,
) -> None:
    equation = Equation("velocity", [Diffusion(mesh, VISCOSITY)])
    state = State(mesh, {"velocity": exact_spectral(mesh, 0)})
    time_series = None
    if source is not None:
        time_series = {source: TimeSeries(energy_requests(state["velocity"]), INTERVAL)}
    outputs = Outputs(directory, INTERVAL, time_series)
    simulation = Simulation(mesh, [equation], IFRK4(FixedTimeStep(TIME_STEP)), outputs)
    simulation.run(state, end)


def write_energies(
    directory: Path, mesh: Mesh, indices: Iterable[int] | None = None
) -> None:
    loaded = State(mesh, {"velocity": exact_spectral(mesh, 0)})
    plan = Plan(energy_requests(loaded["velocity"]), mesh, name="energies")
    for snapshot in snapshots(directory, mesh, indices):
        snapshot.load(loaded)
        for name, value in plan.evaluate().items():
            snapshot.write(name, value)


def write_noise(directory: Path, mesh: Mesh) -> None:
    generator = torch.Generator().manual_seed(0)
    for snapshot in snapshots(directory, mesh):
        snapshot.write(
            "noise", torch.randn(COMPONENTS, generator=generator, dtype=torch.float64)
        )


def energies_run(directory: Path, source: str | None, end: float = 1) -> None:
    mesh = make_mesh()
    if source is not None:
        run(mesh, directory, end, source)
        return
    run(mesh, directory, end)
    write_energies(directory, mesh)


def noise_run(directory: Path, end: float) -> None:
    mesh = make_mesh()
    run(mesh, directory, end)
    write_noise(directory, mesh)


def block_standard_error(samples: torch.Tensor, block_length: int) -> torch.Tensor:
    blocks = samples.shape[0] // block_length
    used = samples[: blocks * block_length]
    means = used.reshape(blocks, block_length, *samples.shape[1:]).mean(dim=1)
    return means.std(dim=0, correction=1) / math.sqrt(blocks)


def test_the_window_means_of_diagnostics_match_their_analytic_values(
    tmp_path: Path,
) -> None:
    source = TIME_SERIES
    energies_run(tmp_path / "run", source)
    statistic = tmp_path / "time_statistics.h5"

    window_statistic(
        tmp_path / "run",
        time_series=source,
        path=statistic,
        names=NAMES,
        start=0.25,
        end=1,
        block_length=2,
    )

    times = [0.25, 0.5, 0.75, 1.0]
    expected = torch.stack([exact_spectrum(time) for time in times]).mean(dim=0)
    exact = torch.tensor([exact_energy(time) for time in times], dtype=torch.float64)
    average = read_window_statistic(statistic)
    spectrum = average["mean/spectrum"]
    spectrum_error = average["standard_error/spectrum"]
    dissipation = average["mean/dissipation"]
    dissipation_error = average["standard_error/dissipation"]
    energy = average["mean/energy"]
    energy_error = average["standard_error/energy"]
    torch.testing.assert_close(spectrum, expected, rtol=0, atol=1e-14)
    assert spectrum_error.shape == expected.shape
    assert dissipation.item() == pytest.approx(
        sum(exact_dissipation(time) for time in times) / len(times), rel=1e-12
    )
    assert dissipation_error.shape == ()
    assert energy.item() == pytest.approx(exact.mean().item(), rel=1e-12)
    assert energy_error.item() == pytest.approx(
        block_standard_error(exact, 2).item(), rel=1e-10
    )


def test_the_standard_error_of_independent_samples_matches_their_variance(
    tmp_path: Path,
) -> None:
    noise_run(tmp_path / "run", 2)
    statistic = tmp_path / "time_statistics.h5"

    window_statistic(
        tmp_path / "run",
        path=statistic,
        names=["noise"],
        start=0.25,
        end=2,
        block_length=2,
    )

    standard_error = read_window_statistic(statistic)["standard_error/noise"]
    samples = 8
    assert standard_error.square().mean().item() == pytest.approx(1 / samples, rel=0.05)
