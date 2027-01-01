import math
import shutil
from pathlib import Path

import h5py
import numpy as np
import pytest
import torch

from fields import make_mesh
from output_files import assert_same_output
from specflow.equation import Equation
from specflow.graph.plan import evaluate
from specflow.graph.requests import Request
from specflow.graph.state import TIME, State
from specflow.integrators import IFRK4, TimeStepLimiter
from specflow.mesh import Mesh
from specflow.numerics.dealiasing import TwoThirdsRule
from specflow.numerics.shells import (
    WAVENUMBER,
    ShellIntegral,
    ShellWavenumbers,
    SpectralFlux,
)
from specflow.numerics.spectral import Project, band_edge
from specflow.outputs import (
    Diagnostics,
    Outputs,
    Restart,
    gather,
)
from specflow.physics import flows
from specflow.physics.kinematics import CFLRate
from specflow.physics.spectra import BudgetSpectrum
from specflow.processing.relative import (
    write_relative_dissipation,
    write_relative_flux,
)
from specflow.processing.statistics import read_window_statistic, window_statistic
from specflow.processing.time_series import TIME_SERIES
from specflow.request_sets import Requests, energetics, planes, spectra
from specflow.run_info import INFO_NAME, RunInfo
from specflow.simulation import Simulation
from specflow.snapshots import read_dataset, snapshot_indices, snapshot_path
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
PLANES_INTERVAL = 1.0
SERIES_INTERVAL = 0.5
RESTART_INTERVAL = 1.0
RESUME_POINTS = 16
RESUME_END = 6.0
INTERRUPTED_SNAPSHOT = 4
SNAPSHOT_PAST_THE_END = 13
BALANCE_POINTS = 32
BALANCE_END = 30.0
WINDOW_START = 10.0
RELATIVE_WINDOW_START = 2.0
BLOCK_LENGTH = 4
STANDARD_ERRORS = 2
FLUX_RELATIVE_TOLERANCE = 1e-5
FLUX_ABSOLUTE_TOLERANCE = 1e-8
DISSIPATION_TOLERANCE = 1e-6


def initial_velocity_spectral(mesh: Mesh) -> torch.Tensor:
    wavenumbers = evaluate(ShellWavenumbers(), mesh)
    ratio = wavenumbers / LARGEST_FORCED_WAVENUMBER
    spectrum = ratio.pow(4).mul_(ratio.square().mul_(-2).exp_())
    largest = band_edge(TwoThirdsRule.radius, mesh.points, mesh.length)
    spectrum.masked_fill_(wavenumbers > largest, 0.0)
    spectrum.mul_(INITIAL_ENERGY / (spectrum.sum() * wavenumbers[1]))
    generator = torch.Generator().manual_seed(1)
    return flows.random_velocity_spectral(mesh, spectrum, generator)


def run(points: int, output: Path, end: float, resume: int | None = None) -> None:
    mesh = make_mesh(points, 3, LENGTH)
    largest = band_edge(TwoThirdsRule.radius, points, LENGTH)
    kolmogorov_length = TARGET_RESOLUTION / largest
    viscosity = (kolmogorov_length**4 * TARGET_DISSIPATION) ** (1 / 3)
    diffusion = Diffusion(viscosity)
    advection = AdvectionRotationalFormVector(TwoThirdsRule, velocity=VELOCITY)
    forcing = ForcingOrnsteinUhlenbeck(
        mesh, CORRELATION_TIME, AMPLITUDE, LARGEST_FORCED_WAVENUMBER, 0, name="forcing"
    )
    equation = Equation(VELOCITY, [diffusion, advection, forcing], projection=Project)
    arguments = State(mesh, [VELOCITY])
    integrator = IFRK4(
        INITIAL_TIME_STEP,
        [TimeStepLimiter("cfl", CFLRate(arguments[VELOCITY]), CFL_TARGET)],
    )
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
    series: Requests = {
        **energetics(mesh, velocity, viscosity, equation.tendency(state, state[TIME])),
        **spectra(velocity, contributions),
        "flux": Request(
            SpectralFlux(BudgetSpectrum(velocity, contributions["advection"])),
            r"$\Pi(\kappa)$",
            (WAVENUMBER,),
        ),
        "injection_rate": Request(
            ShellIntegral(BudgetSpectrum(velocity, contributions["forcing"])),
            r"$\varepsilon_\mathrm{inj}$",
        ),
    }
    outputs = Outputs(
        output,
        RunInfo({}),
        [
            Diagnostics(series, SERIES_INTERVAL),
            Diagnostics(planes(velocity, viscosity), PLANES_INTERVAL),
            Restart(RESTART_INTERVAL),
        ],
    )
    if resume is None:
        simulation.run({VELOCITY: initial_velocity_spectral(mesh)}, end, outputs)
    else:
        simulation.resume(resume, end, outputs)
    gather(output, f"{TIME_SERIES}.h5", series)


def resumes(output: Path) -> int:
    with h5py.File(output / INFO_NAME, "r") as run_info:
        return read_dataset(run_info, "resumes/time").shape[0]


def test_resume_continues_an_interrupted_run_to_the_same_output(
    tmp_path: Path,
) -> None:
    whole, interrupted = tmp_path / "whole", tmp_path / "interrupted"
    run(RESUME_POINTS, whole, RESUME_END)
    shutil.copytree(whole, interrupted)
    shutil.copytree(
        snapshot_path(interrupted, snapshot_indices(interrupted)[-1]),
        snapshot_path(interrupted, SNAPSHOT_PAST_THE_END),
    )

    run(RESUME_POINTS, interrupted, RESUME_END, INTERRUPTED_SNAPSHOT)

    assert_same_output(interrupted, whole)
    assert resumes(interrupted) == 1


def test_the_forced_flow_balances_injection_and_dissipation(tmp_path: Path) -> None:
    run(BALANCE_POINTS, tmp_path, BALANCE_END)
    path = tmp_path / "forced_hit_statistics.h5"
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
    assert injection == pytest.approx(dissipation, abs=STANDARD_ERRORS * errors)


def test_the_relative_flux_and_dissipation_are_ratios_of_window_means(
    tmp_path: Path,
) -> None:
    run(RESUME_POINTS, tmp_path, RESUME_END)
    path = tmp_path / "forced_hit_statistics.h5"
    window_statistic(
        tmp_path,
        time_series=TIME_SERIES,
        path=path,
        names=("dissipation_rate", "flux", "diffusion_budget_spectrum"),
        start=RELATIVE_WINDOW_START,
        end=RESUME_END,
        block_length=2,
    )
    mesh = make_mesh(RESUME_POINTS, 3, LENGTH)

    write_relative_flux(
        path, mesh, "relative_flux", r"$\Pi / \varepsilon$", "flux", "dissipation_rate"
    )
    write_relative_dissipation(
        path,
        mesh,
        "relative_dissipation",
        r"$D / \varepsilon$",
        "diffusion_budget_spectrum",
        "dissipation_rate",
    )

    window = read_window_statistic(path)
    expected = window["mean/flux"] / window["mean/dissipation_rate"]
    torch.testing.assert_close(
        window["relative_flux"],
        expected,
        rtol=FLUX_RELATIVE_TOLERANCE,
        atol=FLUX_ABSOLUTE_TOLERANCE,
    )
    assert window["relative_dissipation"][-1].item() == pytest.approx(
        1.0, abs=DISSIPATION_TOLERANCE
    )
    with h5py.File(path, "r") as statistics:
        flux = statistics["mean/flux"]
        for name in ("relative_flux", "relative_dissipation"):
            attributes = statistics[name].attrs
            assert attributes["label"]
            for attribute in ("coordinate_names", "coordinate_values_wavenumber"):
                assert np.array_equal(
                    np.asarray(attributes[attribute]),
                    np.asarray(flux.attrs[attribute]),
                )
