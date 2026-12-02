r"""Homogeneous isotropic turbulence forced at its largest scales.

An Ornstein-Uhlenbeck forcing drives the modes with $0 < |\kappa| \le 2 \cdot 2\pi / L$
of a random velocity with a prescribed energy spectrum. The viscosity is derived
from $N$ so that $\kappa_\text{max} \eta = 1.5$ at the target dissipation 0.1. For
a fixed correlation time, the amplitude of the forcing, the large-eddy time and
the steady maximum of $\sum_i |u_i|$ were calibrated once, at $N = 128$, where
$Re_\lambda \approx 60$. The time series of the output directory, ``forced_hit_<N>``
by default, holds the kinetic energy and that of the fluctuation, the dissipation, the
enstrophy and the injection rate, about once per snapshot interval in the steady
state. Each snapshot, every half large-eddy time, also holds the energy spectrum, the
budget spectra of advection, diffusion and forcing, and the raw moments and histogram
counts of the longitudinal derivatives. After the run, an offline pass writes the
diagnostics of the time series into each snapshot not yet holding them. The window
starts after 10 large-eddy times and lasts 20; at the end, the case writes the window
statistic of every snapshot diagnostic into the output directory and logs it, the
derivative skewness standardized from the window means of the raw moments, taken over
the components; resuming a run whose window statistic exists only logs the window
statistic it already wrote.

Usage: ``python cases/forced_hit.py N [--output DIRECTORY] [--resume]``.
"""

import argparse
import logging
import math
from collections.abc import Callable
from pathlib import Path

import h5py
import torch

from specflow import flows
from specflow.dealiasing import TwoThirdsDealiasing
from specflow.decomposition import SerialDecomposition
from specflow.equation import Equation
from specflow.integrators import IFRK4, CFLTimeStep
from specflow.mesh import Mesh
from specflow.outputs import Diagnostic, Outputs, snapshots
from specflow.processing import diagnostics, distributions, scales, spectra
from specflow.processing.spectra import Shells
from specflow.processing.statistics import TIME_STATISTICS_NAME, window_statistic
from specflow.simulation import Simulation
from specflow.terms import (
    Diffusion,
    DivergenceAdvection,
    OrnsteinUhlenbeckForcing,
    State,
)

LENGTH = 2 * math.pi
LARGEST_FORCED_WAVENUMBER = 2 * 2 * math.pi / LENGTH
TARGET_DISSIPATION = 0.1
TARGET_RESOLUTION = 1.5
CORRELATION_TIME = 0.5
AMPLITUDE = 0.45
FORCING_SEED = 0
INITIAL_ENERGY = 0.5
VELOCITY_SEED = 1
LARGE_EDDY_TIME = 2.25
STEADY_SPEED = 4.1
CFL_TARGET = 0.5
INITIAL_TIME_STEP = 1e-3
SNAPSHOT_INTERVAL = LARGE_EDDY_TIME / 2
WINDOW_START = 10 * LARGE_EDDY_TIME
END = WINDOW_START + 20 * LARGE_EDDY_TIME
BLOCK_LENGTH = 4
DERIVATIVE_BOUND = 20.0
DERIVATIVE_BINS = 200

logger = logging.getLogger(__name__)


def derived_viscosity(mesh: Mesh) -> float:
    r"""Return the viscosity giving the target resolution at the target dissipation.

    It is $\nu = (\eta^4 \varepsilon)^{1/3}$ with $\eta = 1.5 / \kappa_\text{max}$.
    """
    largest = 2 * math.pi / mesh.length * mesh.points / 3
    kolmogorov_length = TARGET_RESOLUTION / largest
    return (kolmogorov_length**4 * TARGET_DISSIPATION) ** (1 / 3)


def diagnostics_interval(mesh: Mesh) -> int:
    """Return the number of steps in a snapshot interval of the steady state."""
    time_step = CFL_TARGET * mesh.spacing / STEADY_SPEED
    return max(1, round(SNAPSHOT_INTERVAL / time_step))


def initial_velocity_spectral(mesh: Mesh) -> torch.Tensor:
    r"""Return the random initial velocity, seeded, holding the initial energy.

    Its energy spectrum is $E \propto \kappa^4 e^{-2 (\kappa / \kappa_f)^2}$, cut
    above $\kappa_\text{max}$.
    """
    shells = Shells(mesh)
    wavenumbers = shells.wavenumbers
    ratio = wavenumbers / LARGEST_FORCED_WAVENUMBER
    spectrum = ratio.pow(4).mul_(ratio.square().mul_(-2).exp_())
    largest = 2 * math.pi / mesh.length * mesh.points / 3
    spectrum.masked_fill_(wavenumbers > largest, 0.0)
    spectrum.mul_(INITIAL_ENERGY / (spectrum.sum() * wavenumbers[1]))
    generator = torch.Generator().manual_seed(VELOCITY_SEED)
    return flows.random_velocity_spectral(mesh, spectrum, generator)


def per_sample_time[T](
    compute: Callable[[State, float], T], uses: int
) -> Callable[[State, float], T]:
    """Return ``compute``, evaluated once per sample time and reused within it.

    The value is released after its ``uses`` reads at a sample time, so that it
    holds no memory between sample times.
    """
    latest: dict[float, T] = {}
    reads: dict[float, int] = {}

    def reused(state: State, time: float) -> T:
        if time not in latest:
            latest.clear()
            reads.clear()
            latest[time] = compute(state, time)
            reads[time] = 0
        reads[time] += 1
        if reads[time] < uses:
            return latest[time]
        reads.clear()
        return latest.pop(time)

    return reused


def time_series_diagnostics(
    mesh: Mesh, forcing: OrnsteinUhlenbeckForcing, viscosity: float
) -> dict[str, Diagnostic]:
    """Return the diagnostics written to the time series, by name."""

    def kinetic_energy(state: State, time: float) -> torch.Tensor:
        return diagnostics.kinetic_energy(mesh, state["velocity"])

    def fluctuation_kinetic_energy(state: State, time: float) -> torch.Tensor:
        return diagnostics.fluctuation_kinetic_energy(mesh, state["velocity"])

    def dissipation(state: State, time: float) -> torch.Tensor:
        return diagnostics.dissipation(mesh, state["velocity"], viscosity)

    def enstrophy(state: State, time: float) -> torch.Tensor:
        return diagnostics.enstrophy(mesh, state["velocity"])

    def injection_rate(state: State, time: float) -> torch.Tensor:
        forcing_spectral = forcing.contribution(state, time)
        return diagnostics.injection_rate(mesh, state["velocity"], forcing_spectral)

    return {
        "kinetic_energy": kinetic_energy,
        "fluctuation_kinetic_energy": fluctuation_kinetic_energy,
        "dissipation": dissipation,
        "enstrophy": enstrophy,
        "injection_rate": injection_rate,
    }


def sampled_diagnostics(mesh: Mesh, equation: Equation) -> dict[str, Diagnostic]:
    """Return the diagnostics written into each snapshot, by name."""
    shells = Shells(mesh)
    edges = torch.linspace(
        -DERIVATIVE_BOUND,
        DERIVATIVE_BOUND,
        DERIVATIVE_BINS + 1,
        dtype=mesh.dtype,
        device=mesh.device,
    )
    budget_terms = ("advection", "diffusion", "forcing")
    contributions = per_sample_time(equation.contributions, len(budget_terms))

    def longitudinal_derivatives(state: State, time: float) -> torch.Tensor:
        return diagnostics.longitudinal_derivatives(mesh, state["velocity"])

    derivatives_physical = per_sample_time(longitudinal_derivatives, 2)

    def energy_spectrum(state: State, time: float) -> torch.Tensor:
        return spectra.energy_spectrum(shells, state["velocity"])

    def budget_spectrum(term: str) -> Diagnostic:
        def budget(state: State, time: float) -> torch.Tensor:
            contribution_spectral = contributions(state, time)[term]
            return spectra.budget_spectrum(
                shells, state["velocity"], contribution_spectral
            )

        return budget

    def derivative_moments(state: State, time: float) -> torch.Tensor:
        return distributions.raw_moments(mesh, derivatives_physical(state, time))

    def derivative_counts(state: State, time: float) -> torch.Tensor:
        return distributions.histogram(mesh, derivatives_physical(state, time), edges)

    return {
        "energy_spectrum": energy_spectrum,
        **{f"{term}_budget_spectrum": budget_spectrum(term) for term in budget_terms},
        "longitudinal_derivative_moments": derivative_moments,
        "longitudinal_derivative_counts": derivative_counts,
    }


def write_energy_budget(
    directory: Path,
    mesh: Mesh,
    forcing: OrnsteinUhlenbeckForcing,
    viscosity: float,
) -> None:
    """Write the diagnostics of the time series into the snapshots lacking them.

    The forcing resumes the stochastic process of each snapshot for its injection
    rate.
    """
    process = forcing.stochastic_processes[0]
    for snapshot in snapshots(directory, mesh):
        with h5py.File(snapshot.path, "r") as file:
            if "diagnostics/kinetic_energy" in file:
                continue
        velocity_spectral = snapshot.state["velocity"]
        process.resume(snapshot.stochastic_processes[process.name])
        forcing_spectral = forcing.contribution(snapshot.state, snapshot.time)
        snapshot.write(
            "kinetic_energy", diagnostics.kinetic_energy(mesh, velocity_spectral)
        )
        snapshot.write(
            "fluctuation_kinetic_energy",
            diagnostics.fluctuation_kinetic_energy(mesh, velocity_spectral),
        )
        snapshot.write(
            "dissipation", diagnostics.dissipation(mesh, velocity_spectral, viscosity)
        )
        snapshot.write("enstrophy", diagnostics.enstrophy(mesh, velocity_spectral))
        snapshot.write(
            "injection_rate",
            diagnostics.injection_rate(mesh, velocity_spectral, forcing_spectral),
        )


def read_window(path: Path) -> dict[str, torch.Tensor]:
    """Return every mean and standard error of a time-statistics file, by path."""
    window: dict[str, torch.Tensor] = {}
    with h5py.File(path, "r") as statistics:
        for kind in ("mean", "standard_error"):
            group = statistics[kind]
            if not isinstance(group, h5py.Group):
                raise ValueError(f"time-statistics entry {kind!r} is not a group")
            for name in group:
                dataset = group[name]
                if not isinstance(dataset, h5py.Dataset):
                    raise ValueError(
                        f"time-statistics entry {kind}/{name} is not a dataset"
                    )
                window[f"{kind}/{name}"] = torch.as_tensor(dataset[()])
    return window


def log_window(mesh: Mesh, path: Path, viscosity: float) -> None:
    """Log the energy balance, scales and derivative skewness of a window."""
    window = read_window(path)
    injection, dissipation = (
        (window[f"mean/{name}"], window[f"standard_error/{name}"])
        for name in ("injection_rate", "dissipation")
    )
    energy = window["mean/fluctuation_kinetic_energy"]
    reynolds = scales.taylor_reynolds_number(energy, dissipation[0], viscosity)
    resolution = scales.resolution(mesh, dissipation[0], viscosity)
    moments = window["mean/longitudinal_derivative_moments"].mean(dim=-1)
    skewness = distributions.standardized_moments(moments)[2]
    logger.info(
        f"injection rate {injection[0].item():.5g} +- {injection[1].item():.2g}, "
        f"dissipation {dissipation[0].item():.5g} +- {dissipation[1].item():.2g}, "
        f"Re_lambda {reynolds.item():.4g}, kappa_max eta {resolution.item():.4g}, "
        f"longitudinal derivative skewness {skewness.item():.4g}"
    )


def main() -> None:
    """Run the case, or resume it, then write and log its window statistic.

    Resuming a run whose window statistic exists only repeats its log.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("points", type=int, help="the number of points N")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--resume", action="store_true")
    arguments = parser.parse_args()
    points: int = arguments.points
    output: Path = arguments.output or Path(f"forced_hit_{points}")
    logging.basicConfig(level=logging.INFO, format="%(name)s: %(message)s")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mesh = Mesh(points, LENGTH, 3, SerialDecomposition(points, 3), device=device)
    viscosity = derived_viscosity(mesh)
    forcing = OrnsteinUhlenbeckForcing(
        mesh, CORRELATION_TIME, AMPLITUDE, LARGEST_FORCED_WAVENUMBER, FORCING_SEED
    )
    terms = [
        Diffusion(mesh, "velocity", viscosity, components=(3,)),
        DivergenceAdvection(mesh, TwoThirdsDealiasing(mesh), "velocity"),
        forcing,
    ]
    equation = Equation("momentum", "velocity", terms, projection=mesh.project)
    series = time_series_diagnostics(mesh, forcing, viscosity)
    sampled = sampled_diagnostics(mesh, equation)
    outputs = Outputs(
        output,
        SNAPSHOT_INTERVAL,
        series,
        diagnostics_interval=diagnostics_interval(mesh),
        sampled=sampled,
    )
    controller = CFLTimeStep(mesh, "velocity", CFL_TARGET, INITIAL_TIME_STEP)
    simulation = Simulation(mesh, [equation], IFRK4(controller), outputs)
    statistics = output / TIME_STATISTICS_NAME
    if arguments.resume and statistics.exists():
        log_window(mesh, statistics, viscosity)
        return
    if arguments.resume:
        simulation.resume(END)
    else:
        state = {"velocity": initial_velocity_spectral(mesh)}
        simulation.run(state, END)
    write_energy_budget(output, mesh, forcing, viscosity)
    names = [*series, *sampled]
    window_statistic(output, statistics, names, WINDOW_START, END, BLOCK_LENGTH)
    log_window(mesh, statistics, viscosity)


if __name__ == "__main__":
    main()
