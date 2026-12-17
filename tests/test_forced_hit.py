import math
import shutil
from pathlib import Path

import h5py
import torch

from output_files import assert_same_output
from specflow.equation import Equation
from specflow.graph.expressions import Expression
from specflow.graph.with_attributes import WithAttributes
from specflow.graph.plan import evaluate
from specflow.graph.state import TIME
from specflow.integrators import IFRK4, CFLLimiter
from specflow.mesh import Mesh
from specflow.numerics.dealiasing import TwoThirdsRule
from specflow.numerics.shells import ShellIntegral, ShellWavenumbers
from specflow.numerics.spectral import Project, band_edge
from specflow.outputs import TIME_STATISTICS_NAME, Outputs, TimeSeries
from specflow.physics import flows
from specflow.physics.spectra import BudgetSpectrum
from specflow.processing.statistics import read_window_statistic, window_statistic
from specflow.processing.time_series import TIME_SERIES
from specflow.request_sets import energetics, planes, spectra
from specflow.run_info import RunInfo
from specflow.simulation import Simulation
from specflow.snapshots import read_dataset
from specflow.terms import (
    AdvectionRotationalFormVector,
    Diffusion,
    ForcingOrnsteinUhlenbeck,
)

VELOCITY = "velocity"
LENGTH = 2 * math.pi
LARGEST_FORCED_WAVENUMBER = 2.0
TARGET_DISSIPATION = 0.1
TARGET_RESOLUTION = 1.5
CORRELATION_TIME = 0.5
AMPLITUDE = 0.45
INITIAL_ENERGY = 0.5
CFL_TARGET = 0.5
INITIAL_TIME_STEP = 1e-3
SNAPSHOT_INTERVAL = 1.0
SERIES_INTERVAL = 0.5
RESUME_POINTS = 16
RESUME_END = 6.0
INTERRUPTED_SNAPSHOT = 3
BALANCE_POINTS = 32
BALANCE_END = 30.0
WINDOW_START = 10.0
BLOCK_LENGTH = 4
TIME_SERIES_FILES = ("time_series.h5", "planes.h5", "run_info.h5")


def initial_velocity_spectral(mesh: Mesh) -> torch.Tensor:
    wavenumbers = evaluate(ShellWavenumbers(), mesh)
    ratio = wavenumbers / LARGEST_FORCED_WAVENUMBER
    spectrum = ratio.pow(4).mul_(ratio.square().mul_(-2).exp_())
    largest = band_edge(TwoThirdsRule.radius, mesh.points, mesh.length)
    spectrum.masked_fill_(wavenumbers > largest, 0.0)
    spectrum.mul_(INITIAL_ENERGY / (spectrum.sum() * wavenumbers[1]))
    generator = torch.Generator().manual_seed(1)
    return flows.random_velocity_spectral(mesh, spectrum, generator)


def run(points: int, output: Path, end: float, resume: bool = False) -> None:
    mesh = Mesh(points, LENGTH, 3)
    largest = band_edge(TwoThirdsRule.radius, points, LENGTH)
    kolmogorov_length = TARGET_RESOLUTION / largest
    viscosity = (kolmogorov_length**4 * TARGET_DISSIPATION) ** (1 / 3)
    diffusion = Diffusion(viscosity)
    advection = AdvectionRotationalFormVector(TwoThirdsRule, velocity=VELOCITY)
    forcing = ForcingOrnsteinUhlenbeck(
        mesh, CORRELATION_TIME, AMPLITUDE, LARGEST_FORCED_WAVENUMBER, 0, name="forcing"
    )
    equation = Equation(VELOCITY, [diffusion, advection, forcing], projection=Project)
    integrator = IFRK4(INITIAL_TIME_STEP, [CFLLimiter(VELOCITY, CFL_TARGET)])
    simulation = Simulation(mesh, [equation], integrator)
    state = simulation.state
    velocity = state[VELOCITY]
    contributions = {
        name: equation.contribution(term, state, state[TIME])
        for name, term in (
            ("advection", advection),
            ("diffusion", diffusion),
            ("forcing", forcing),
        )
    }
    series: dict[str, Expression | WithAttributes] = {
        **energetics(mesh, velocity, viscosity, equation.tendency(state, state[TIME])),
        **spectra(velocity, contributions),
        "injection_rate": ShellIntegral(
            BudgetSpectrum(velocity, contributions["forcing"])
        ),
    }
    outputs = Outputs(
        output,
        SNAPSHOT_INTERVAL,
        RunInfo({}),
        {
            TIME_SERIES: TimeSeries(series, SERIES_INTERVAL),
            "planes": TimeSeries(planes(velocity, viscosity), SNAPSHOT_INTERVAL),
        },
    )
    if resume:
        simulation.resume(end, outputs)
    else:
        simulation.run({VELOCITY: initial_velocity_spectral(mesh)}, end, outputs)


def interrupt(source: Path, target: Path, snapshot: int) -> None:
    target.mkdir()
    for index in range(snapshot + 1):
        name = f"snapshot_{index:06d}.h5"
        shutil.copy(source / name, target / name)
    for name in TIME_SERIES_FILES:
        shutil.copy(source / name, target / name)


def test_resume_continues_an_interrupted_run_to_the_same_output(
    tmp_path: Path,
) -> None:
    whole, interrupted = tmp_path / "whole", tmp_path / "interrupted"
    run(RESUME_POINTS, whole, RESUME_END)
    interrupt(whole, interrupted, INTERRUPTED_SNAPSHOT)

    run(RESUME_POINTS, interrupted, RESUME_END, resume=True)

    assert_same_output(interrupted, whole)
    with h5py.File(interrupted / "run_info.h5", "r") as run_info:
        assert read_dataset(run_info, "resumes/time").shape == (1,)


def test_the_forced_flow_balances_injection_and_dissipation(tmp_path: Path) -> None:
    run(BALANCE_POINTS, tmp_path, BALANCE_END)
    path = tmp_path / TIME_STATISTICS_NAME
    window_statistic(
        tmp_path,
        time_series=TIME_SERIES,
        path=path,
        names=("injection_rate", "dissipation_rate"),
        start=WINDOW_START,
        end=BALANCE_END,
        block_length=BLOCK_LENGTH,
    )

    window = read_window_statistic(path)

    injection = window["mean/injection_rate"].item()
    dissipation = window["mean/dissipation_rate"].item()
    errors = (
        window["standard_error/injection_rate"].item()
        + window["standard_error/dissipation_rate"].item()
    )
    assert math.isfinite(injection)
    assert abs(injection - dissipation) <= 2 * errors
