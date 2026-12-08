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
from collections.abc import Mapping
from pathlib import Path

import h5py
import torch

from specflow.equation import Equation
from specflow.graph.expressions import Expression, Input
from specflow.graph.plan import evaluate
from specflow.integrators import IFRK4, CFLTimeStep
from specflow.mesh import Mesh
from specflow.numerics.dealiasing import TwoThirdsDealiasing
from specflow.numerics.distributions import Histogram, RawMoments, StandardizedMoments
from specflow.numerics.operations import Plane, Project, ToPhysical
from specflow.numerics.shells import (
    ShellCounts,
    ShellIntegral,
    Shells,
    ShellWavenumbers,
    SpectralFlux,
)
from specflow.outputs import TIME_STATISTICS_NAME, Outputs, TimeSeries
from specflow.physics import flows
from specflow.physics.energetics import (
    DissipationPhysical,
    DissipationRate,
    Enstrophy,
    EnstrophyPhysical,
    FluctuationKineticEnergy,
    KineticEnergy,
)
from specflow.physics.kinematics import (
    LongitudinalDerivativesPhysical,
    VelocityGradientPhysical,
    VorticitySpectral,
)
from specflow.physics.scales import Resolution, TaylorReynoldsNumber
from specflow.physics.spectra import BudgetSpectrum, EnergySpectrum
from specflow.processing.statistics import window_statistic
from specflow.simulation import Simulation
from specflow.terms import (
    AdvectionDivergenceFormVector,
    Diffusion,
    ForcingOrnsteinUhlenbeck,
    Term,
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
    shells = Shells()
    wavenumbers = shells.centres(mesh)
    ratio = wavenumbers / LARGEST_FORCED_WAVENUMBER
    spectrum = ratio.pow(4).mul_(ratio.square().mul_(-2).exp_())
    largest = 2 * math.pi / mesh.length * mesh.points / 3
    spectrum.masked_fill_(wavenumbers > largest, 0.0)
    spectrum.mul_(INITIAL_ENERGY / (spectrum.sum() * wavenumbers[1]))
    generator = torch.Generator().manual_seed(VELOCITY_SEED)
    return flows.random_velocity_spectral(mesh, spectrum, generator)


def requests(
    equation: Equation,
    budget_terms: Mapping[str, Term],
    shells: Shells,
    viscosity: float,
) -> dict[str, Expression]:
    """Return the requests of the scalars time series, by dataset name.

    ``budget_terms`` holds the terms of the equation whose budget spectra are
    requested, by name, among them ``advection`` and ``forcing``.
    """
    velocity = Input("velocity")
    state, time = {"velocity": velocity}, Input("time")
    budgets = {
        name: BudgetSpectrum(velocity, equation.contribution(term, state, time), shells)
        for name, term in budget_terms.items()
    }
    derivatives_physical = LongitudinalDerivativesPhysical(velocity)
    return {
        "kinetic_energy": KineticEnergy(velocity),
        "fluctuation_kinetic_energy": FluctuationKineticEnergy(velocity),
        "dissipation_rate": DissipationRate(velocity, viscosity),
        "enstrophy": Enstrophy(velocity),
        **{f"{name}_budget_spectrum": budget for name, budget in budgets.items()},
        "injection_rate": ShellIntegral(budgets["forcing"], shells),
        "flux": SpectralFlux(budgets["advection"], shells),
        "shell_wavenumbers": ShellWavenumbers(shells),
        "shell_counts": ShellCounts(shells),
        "energy_spectrum": EnergySpectrum(velocity, shells),
        "longitudinal_derivative_moments": RawMoments(derivatives_physical),
        "longitudinal_derivative_counts": Histogram(
            derivatives_physical, DERIVATIVE_BOUND, DERIVATIVE_BINS
        ),
    }


def planes(viscosity: float) -> dict[str, Expression]:
    """Return the requests of the planes time series, by dataset name."""
    velocity = Input("velocity")
    vorticity_physical = ToPhysical(VorticitySpectral(velocity))
    gradient_physical = VelocityGradientPhysical(velocity)
    fields: dict[str, Expression] = {
        "velocity": ToPhysical(velocity),
        "vorticity": vorticity_physical,
        "dissipation": DissipationPhysical(gradient_physical, viscosity),
        "enstrophy": EnstrophyPhysical(vorticity_physical),
    }
    return {f"{name}_plane": Plane(field) for name, field in fields.items()}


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
    window = {name: value.to(mesh.device) for name, value in read_window(path).items()}
    injection, dissipation = (
        (window[f"mean/{name}"], window[f"standard_error/{name}"])
        for name in ("injection_rate", "dissipation_rate")
    )
    energy, dissipation_rate = Input("energy"), Input("dissipation_rate")
    reynolds = evaluate(
        TaylorReynoldsNumber(energy, dissipation_rate, viscosity),
        mesh,
        energy=window["mean/fluctuation_kinetic_energy"],
        dissipation_rate=dissipation[0],
    )
    resolution = evaluate(
        Resolution(dissipation_rate, viscosity), mesh, dissipation_rate=dissipation[0]
    )
    moments = window["mean/longitudinal_derivative_moments"].mean(dim=-1)
    skewness = evaluate(StandardizedMoments(Input("moments")), mesh, moments=moments)[2]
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
    mesh = Mesh(points, LENGTH, 3, device=device)
    viscosity = derived_viscosity(mesh)
    diffusion = Diffusion(viscosity)
    advection = AdvectionDivergenceFormVector(
        TwoThirdsDealiasing(mesh), variable="velocity", velocity="velocity"
    )
    forcing = ForcingOrnsteinUhlenbeck(
        mesh, CORRELATION_TIME, AMPLITUDE, LARGEST_FORCED_WAVENUMBER, FORCING_SEED
    )
    equation = Equation("velocity", [diffusion, advection, forcing], projection=Project)
    budget_terms = {"advection": advection, "diffusion": diffusion, "forcing": forcing}
    time_series = requests(equation, budget_terms, Shells(), viscosity)
    outputs = Outputs(
        output,
        SNAPSHOT_INTERVAL,
        {
            TIME_SERIES: TimeSeries(time_series, SNAPSHOT_INTERVAL),
            PLANES: TimeSeries(planes(viscosity), PLANES_INTERVAL),
        },
    )
    controller = CFLTimeStep(mesh, "velocity", CFL_TARGET, INITIAL_TIME_STEP)
    simulation = Simulation(
        mesh,
        [equation],
        IFRK4(controller),
        outputs,
        stochastic_processes=[forcing.stochastic_process],
    )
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
