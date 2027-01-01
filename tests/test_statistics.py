import math
from pathlib import Path

import h5py
import pytest
import torch

from fields import make_mesh
from specflow.equation import Equation
from specflow.graph.expressions import Expression
from specflow.graph.requests import Diagnostic
from specflow.integrators import IFRK4
from specflow.mesh import Mesh
from specflow.outputs import Diagnostics, Outputs, gather
from specflow.physics import flows
from specflow.physics.energetics import DissipationRate, KineticEnergy
from specflow.physics.spectra import EnergySpectrum
from specflow.processing.statistics import read_window_statistic, window_statistic
from specflow.run_info import RunInfo
from specflow.simulation import Simulation
from specflow.terms import Diffusion

POINTS = 16
LENGTH = 2 * math.pi
VISCOSITY = 0.5
AMPLITUDES = {1: 1.0, 2: -0.5, 3: 0.25}
TIME_STEP = 0.1
INTERVAL = 0.25
COMPONENTS = 4096
NAMES = ("energy", "spectrum", "dissipation")
ROUND_OFF = 1e-14
TOLERANCE = 1e-12
ERROR_TOLERANCE = 1e-10
SAMPLING_TOLERANCE = 0.05

TIME_SERIES = "energies"


def energy_requests(velocity: Expression) -> dict[str, Diagnostic]:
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
    equation = Equation("velocity", [Diffusion(VISCOSITY)])
    simulation = Simulation(mesh, [equation], IFRK4(TIME_STEP))
    velocity = simulation.state["velocity"]
    requests = energy_requests(velocity)
    diagnostics = [] if source is None else [Diagnostics(requests, INTERVAL)]
    outputs = Outputs(directory, RunInfo({}), diagnostics)
    simulation.run({"velocity": exact_spectral(mesh, 0)}, end, outputs)
    if source is not None:
        gather(directory, f"{source}.h5", requests)


def write_noise(directory: Path, end: float) -> None:
    generator = torch.Generator().manual_seed(0)
    times = torch.arange(0, end + INTERVAL / 2, INTERVAL, dtype=torch.float64)
    noise = torch.randn(
        len(times), COMPONENTS, generator=generator, dtype=torch.float64
    )
    with h5py.File(directory / f"{TIME_SERIES}.h5", "w") as series:
        series.create_dataset("time", data=times.numpy())
        series.create_dataset("noise", data=noise.numpy())


def noise_run(directory: Path, end: float) -> None:
    run(make_mesh(POINTS, 1, LENGTH), directory, end)
    write_noise(directory, end)


def block_standard_error(samples: torch.Tensor, block_length: int) -> torch.Tensor:
    blocks = samples.shape[0] // block_length
    used = samples[: blocks * block_length]
    means = used.reshape(blocks, block_length, *samples.shape[1:]).mean(dim=1)
    return means.std(dim=0, correction=1) / math.sqrt(blocks)


def test_the_window_means_of_diagnostics_match_their_analytic_values(
    tmp_path: Path,
) -> None:
    source = TIME_SERIES
    run(make_mesh(POINTS, 1, LENGTH), tmp_path / "run", 1, source)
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
    torch.testing.assert_close(spectrum, expected, rtol=0, atol=ROUND_OFF)
    with (
        h5py.File(statistic, "r") as statistics,
        h5py.File(tmp_path / "run" / "info.h5", "r") as run_info,
    ):
        for name, value in run_info["mesh"].attrs.items():
            assert statistics.attrs[name] == value
    assert spectrum_error.shape == expected.shape
    assert dissipation.item() == pytest.approx(
        sum(exact_dissipation(time) for time in times) / len(times),
        rel=TOLERANCE,
        abs=0,
    )
    assert dissipation_error.shape == ()
    assert energy.item() == pytest.approx(exact.mean().item(), rel=TOLERANCE, abs=0)
    assert energy_error.item() == pytest.approx(
        block_standard_error(exact, 2).item(), rel=ERROR_TOLERANCE, abs=0
    )


def test_the_standard_error_of_independent_samples_matches_their_variance(
    tmp_path: Path,
) -> None:
    noise_run(tmp_path / "run", 2)
    statistic = tmp_path / "time_statistics.h5"

    window_statistic(
        tmp_path / "run",
        time_series=TIME_SERIES,
        path=statistic,
        names=["noise"],
        start=0.25,
        end=2,
        block_length=2,
    )

    standard_error = read_window_statistic(statistic)["standard_error/noise"]
    samples = 8
    assert standard_error.square().mean().item() == pytest.approx(
        1 / samples, rel=SAMPLING_TOLERANCE, abs=0
    )
