r"""Homogeneous isotropic turbulence forced at its largest scales.

An Ornstein-Uhlenbeck forcing drives the modes with $0 < |\kappa| \le 2 \cdot 2\pi / L$
of a random velocity with a prescribed energy spectrum. The viscosity is derived
from $N$ so that $\kappa_\text{max} \eta = 1.5$ at the target dissipation 0.1. For
a fixed correlation time, the amplitude of the forcing, the large-eddy time and
the steady maximum of $\sum_i |u_i|$ were calibrated once, at $N = 128$, where
$Re_\lambda \approx 60$. The run writes a snapshot every half large-eddy time into the
output directory, ``forced_hit_<N>`` by default. After it, an offline pass writes into
each snapshot the kinetic energy and that of the fluctuation, the dissipation, the
enstrophy, the injection rate, the shells, the energy spectrum, the budget spectra of
advection, diffusion and forcing, and the raw moments and histogram counts of the
longitudinal derivatives; the case then stacks the scalars into the time series. The
window starts after 10 large-eddy times and lasts 20; at the end, the case writes the
window statistic of the snapshot diagnostics but the shells into the output directory
and logs it, the scales and the derivative skewness formed from the window means, the
skewness from the raw moments taken over the components.

Usage: ``python cases/forced_hit.py N [--output DIRECTORY] [--resume]``.
"""

import argparse
import logging
import math
from pathlib import Path

import h5py
import torch

from specflow import flows
from specflow.dealiasing import TwoThirdsDealiasing
from specflow.decomposition import SerialDecomposition
from specflow.equation import Equation
from specflow.integrators import IFRK4, CFLTimeStep
from specflow.mesh import Mesh
from specflow.outputs import Outputs, snapshots
from specflow.processing import diagnostics, distributions, scales, spectra
from specflow.processing.spectra import Shells
from specflow.processing.statistics import TIME_STATISTICS_NAME, window_statistic
from specflow.processing.time_series import time_series
from specflow.simulation import Simulation
from specflow.terms import (
    Diffusion,
    DivergenceAdvection,
    OrnsteinUhlenbeckForcing,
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
TIME_SERIES = (
    "kinetic_energy",
    "fluctuation_kinetic_energy",
    "dissipation",
    "enstrophy",
    "injection_rate",
)
BUDGET_TERMS = ("advection", "diffusion", "forcing")
WINDOW = (
    *TIME_SERIES,
    "energy_spectrum",
    *(f"{term}_budget_spectrum" for term in BUDGET_TERMS),
    "longitudinal_derivative_moments",
    "longitudinal_derivative_counts",
)

logger = logging.getLogger(__name__)


def derived_viscosity(mesh: Mesh) -> float:
    r"""Return the viscosity giving the target resolution at the target dissipation.

    It is $\nu = (\eta^4 \varepsilon)^{1/3}$ with $\eta = 1.5 / \kappa_\text{max}$.
    """
    largest = 2 * math.pi / mesh.length * mesh.points / 3
    kolmogorov_length = TARGET_RESOLUTION / largest
    return (kolmogorov_length**4 * TARGET_DISSIPATION) ** (1 / 3)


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


def write_diagnostics(
    directory: Path,
    mesh: Mesh,
    equation: Equation,
    forcing: OrnsteinUhlenbeckForcing,
    viscosity: float,
) -> None:
    """Write the diagnostics of the case into every snapshot of a run.

    The forcing resumes the stochastic process of each snapshot for the injection
    rate and the budget spectra.
    """
    shells = Shells(mesh)
    edges = torch.linspace(
        -DERIVATIVE_BOUND,
        DERIVATIVE_BOUND,
        DERIVATIVE_BINS + 1,
        dtype=mesh.dtype,
        device=mesh.device,
    )
    process = forcing.stochastic_processes[0]
    for snapshot in snapshots(directory, mesh):
        process.resume(snapshot.stochastic_processes[process.name])
        state, time = snapshot.state, snapshot.time
        velocity_spectral = state["velocity"]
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
            diagnostics.injection_rate(
                mesh, velocity_spectral, forcing.contribution(state, time)
            ),
        )
        snapshot.write("shell_wavenumbers", shells.wavenumbers)
        snapshot.write("shell_counts", shells.counts)
        snapshot.write(
            "energy_spectrum", spectra.energy_spectrum(shells, velocity_spectral)
        )
        contributions = equation.contributions(state, time)
        for term in BUDGET_TERMS:
            snapshot.write(
                f"{term}_budget_spectrum",
                spectra.budget_spectrum(shells, velocity_spectral, contributions[term]),
            )
        derivatives_physical = diagnostics.longitudinal_derivatives(
            mesh, velocity_spectral
        )
        snapshot.write(
            "longitudinal_derivative_moments",
            distributions.raw_moments(mesh, derivatives_physical),
        )
        snapshot.write(
            "longitudinal_derivative_counts",
            distributions.histogram(mesh, derivatives_physical, edges),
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
    """Run the case, or resume it, then process its snapshots and log its window."""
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
    outputs = Outputs(output, SNAPSHOT_INTERVAL)
    controller = CFLTimeStep(mesh, "velocity", CFL_TARGET, INITIAL_TIME_STEP)
    simulation = Simulation(mesh, [equation], IFRK4(controller), outputs)
    if arguments.resume:
        simulation.resume(END)
    else:
        state = {"velocity": initial_velocity_spectral(mesh)}
        simulation.run(state, END)
    write_diagnostics(output, mesh, equation, forcing, viscosity)
    time_series(output, TIME_SERIES)
    statistics = output / TIME_STATISTICS_NAME
    window_statistic(output, statistics, WINDOW, WINDOW_START, END, BLOCK_LENGTH)
    log_window(mesh, statistics, viscosity)


if __name__ == "__main__":
    main()
