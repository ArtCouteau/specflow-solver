r"""Homogeneous isotropic turbulence forced at its largest scales.

An Ornstein-Uhlenbeck forcing drives the modes with $0 < |\kappa| \le 2 \cdot 2\pi / L$
of a random velocity with a prescribed energy spectrum. The viscosity is derived from
$N$ so that $\kappa_\text{max} \eta = 1.5$ at the target dissipation 0.1. For a fixed
correlation time, the amplitude of the forcing and the large-eddy time were calibrated
once, at $N = 128$, where $Re_\lambda \approx 60$. The run writes a snapshot every half
large-eddy time into the output directory, ``forced_hit_<N>`` by default. Its online
pass writes into the time series ``time_series.h5``, at every snapshot interval, the
kinetic energy and that of the fluctuation, the dissipation rate, the enstrophy, the
injection rate, the shells, the energy spectrum, the budget spectra of advection,
diffusion and forcing, the flux of advection, the raw moments and histogram counts of
the longitudinal derivatives. It writes into the time series ``planes.h5``, every
large-eddy time, the velocity, the vorticity, the local dissipation and the local
enstrophy in the plane $x_3 = 0$. The window starts after 10 large-eddy times and lasts
20; at the end, the case writes the window statistic of ``time_series.h5`` but the
shells and the flux into the output directory and logs it, the scales and the
derivative skewness formed from the window means, the skewness from the raw moments
taken over the components; resuming a finished run logs the window statistic it already
wrote.

Usage: ``python cases/forced_hit.py N [--output DIRECTORY] [--resume]``.
"""

import argparse
import logging
import math
from pathlib import Path

import h5py
import torch

from specflow.equation import Equation
from specflow.integrators import IFRK4, CFLTimeStep
from specflow.mesh import Mesh
from specflow.numerics import distributions, operators
from specflow.numerics.dealiasing import TwoThirdsDealiasing
from specflow.numerics.decomposition import SerialDecomposition
from specflow.numerics.shells import (
    Shells,
    flux,
    shell_counts,
    shell_integral,
    shell_wavenumbers,
)
from specflow.outputs import TIME_STATISTICS_NAME, Outputs, TimeSeries
from specflow.physics import energetics, flows, kinematics, scales, spectra
from specflow.processing import contributions
from specflow.processing.evaluation import Expression, Request, apply, variable
from specflow.processing.statistics import window_statistic
from specflow.simulation import Simulation
from specflow.terms import (
    AdvectionDivergenceForm,
    Diffusion,
    ForcingOrnsteinUhlenbeck,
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
CFL_TARGET = 0.5
INITIAL_TIME_STEP = 1e-3
SNAPSHOT_INTERVAL = LARGE_EDDY_TIME / 2
WINDOW_START = 10 * LARGE_EDDY_TIME
END = WINDOW_START + 20 * LARGE_EDDY_TIME
BLOCK_LENGTH = 4
TIME_SERIES = "time_series"
PLANES = "planes"
PLANES_INTERVAL = LARGE_EDDY_TIME
DERIVATIVE_BOUND = 20.0
DERIVATIVE_BINS = 200
BUDGET_TERMS = ("advection", "diffusion", "forcing")
WINDOW = (
    "kinetic_energy",
    "fluctuation_kinetic_energy",
    "dissipation_rate",
    "enstrophy",
    "injection_rate",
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


def momentum(term: str) -> Expression:
    """Return the contribution of a term to the momentum equation."""
    return apply(contributions.contribution_spectral, equation="momentum", term=term)


def requests() -> dict[str, Request]:
    """Return the requests of the scalars time series, by dataset name."""
    budgets = {
        term: apply(spectra.budget_spectrum, momentum(term)) for term in BUDGET_TERMS
    }
    derivatives = kinematics.longitudinal_derivatives_physical
    return {
        "kinetic_energy": energetics.kinetic_energy,
        "fluctuation_kinetic_energy": energetics.fluctuation_kinetic_energy,
        "dissipation_rate": energetics.dissipation_rate,
        "enstrophy": energetics.enstrophy,
        **{f"{term}_budget_spectrum": budget for term, budget in budgets.items()},
        "injection_rate": apply(shell_integral, budgets["forcing"]),
        "flux": apply(flux, budgets["advection"]),
        "shell_wavenumbers": shell_wavenumbers,
        "shell_counts": shell_counts,
        "energy_spectrum": spectra.energy_spectrum,
        "longitudinal_derivative_moments": apply(
            distributions.raw_moments, derivatives
        ),
        "longitudinal_derivative_counts": apply(
            distributions.histogram,
            derivatives,
            bound=DERIVATIVE_BOUND,
            bins=DERIVATIVE_BINS,
        ),
    }


def planes() -> dict[str, Request]:
    """Return the requests of the planes time series, by dataset name."""
    fields: dict[str, Request] = {
        "velocity": apply(operators.to_physical, variable("velocity")),
        "vorticity": apply(operators.to_physical, kinematics.vorticity_spectral),
        "dissipation": energetics.dissipation_physical,
        "enstrophy": energetics.enstrophy_physical,
    }
    return {
        f"{name}_plane": apply(operators.plane, field) for name, field in fields.items()
    }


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
        for name in ("injection_rate", "dissipation_rate")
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
    """Run the case, or resume it, then write and log its window statistic."""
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
    terms = [
        Diffusion(mesh, "velocity", viscosity, components=(3,)),
        AdvectionDivergenceForm(mesh, TwoThirdsDealiasing(mesh), "velocity"),
        ForcingOrnsteinUhlenbeck(
            mesh, CORRELATION_TIME, AMPLITUDE, LARGEST_FORCED_WAVENUMBER, FORCING_SEED
        ),
    ]
    equation = Equation("momentum", "velocity", terms, projection=mesh.project)
    outputs = Outputs(
        output,
        SNAPSHOT_INTERVAL,
        {
            TIME_SERIES: TimeSeries(requests(), SNAPSHOT_INTERVAL),
            PLANES: TimeSeries(planes(), PLANES_INTERVAL),
        },
        {"mesh": mesh, "viscosity": viscosity, "shells": Shells(mesh)},
    )
    controller = CFLTimeStep(mesh, "velocity", CFL_TARGET, INITIAL_TIME_STEP)
    simulation = Simulation(mesh, [equation], IFRK4(controller), outputs)
    if arguments.resume:
        simulation.resume(END)
    else:
        state = {"velocity": initial_velocity_spectral(mesh)}
        simulation.run(state, END)

    statistics = output / TIME_STATISTICS_NAME
    if not statistics.exists():
        window_statistic(
            output,
            TIME_SERIES,
            statistics,
            WINDOW,
            WINDOW_START,
            END,
            BLOCK_LENGTH,
        )
    log_window(mesh, statistics, viscosity)


if __name__ == "__main__":
    main()
