"""Homogeneous isotropic turbulence forced at its largest scales, without a model."""

import argparse
import logging
import math
from collections.abc import Mapping
from pathlib import Path

import torch

from specflow.equation import Equation
from specflow.graph.expressions import Capture, total
from specflow.graph.requests import Request
from specflow.graph.plan import evaluate
from specflow.graph.state import TIME
from specflow.integrators import IFRK4, CFLLimiter
from specflow.logs import configure_logging
from specflow.mesh import Mesh
from specflow.numerics.dealiasing import TwoThirdsRule
from specflow.numerics.shells import (
    ShellIntegral,
    WAVENUMBER,
    ShellWavenumbers,
    SpectralFlux,
)
from specflow.numerics.spectral import Project, band_edge
from specflow.outputs import Diagnostics, Outputs, gather
from specflow.physics import flows
from specflow.physics.energetics import (
    FluctuationKineticEnergy,
    ReynoldsStress,
)
from specflow.physics.scales import Resolution, TaylorReynoldsNumber
from specflow.physics.spectra import (
    BudgetSpectrum,
    EnstrophyBudgetSpectrum,
    EnstrophySpectrum,
    HelicitySpectrum,
    ReynoldsStressSpectrum,
)
from specflow.processing.export import export
from specflow.processing.statistics import (
    read_window_statistic,
    window_statistic,
    write_window_group,
)
from specflow.request_sets import (
    Requests,
    energetics,
    planes,
    spectra,
    time_stepping,
)
from specflow.run_info import RunInfo
from specflow.simulation import Simulation
from specflow.terms import (
    AdvectionRotationalFormVector,
    Diffusion,
    DiffusiveTerm,
    ForcingOrnsteinUhlenbeck,
    Term,
)

VELOCITY = "velocity"
DEALIASING = TwoThirdsRule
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
SERIES_INTERVAL = LARGE_EDDY_TIME / 2
PLANES_INTERVAL = LARGE_EDDY_TIME
WINDOW_START = 10 * LARGE_EDDY_TIME
END = WINDOW_START + 20 * LARGE_EDDY_TIME
BLOCK_LENGTH = 4
BUDGET_TERMS = ("advection", "diffusion", "forcing")
WINDOW = (
    "kinetic_energy",
    "fluctuation_kinetic_energy",
    "dissipation_rate",
    "enstrophy",
    "enstrophy_rate",
    "helicity",
    "kinetic_energy_rate",
    "injection_rate",
    "flux",
    "energy_spectrum",
    "enstrophy_spectrum",
    "helicity_spectrum",
    "reynolds_stress",
    "reynolds_stress_spectrum",
    *(f"{term}_budget_spectrum" for term in BUDGET_TERMS),
    *(f"{term}_enstrophy_budget_spectrum" for term in BUDGET_TERMS),
)

logger = logging.getLogger("specflow.cases." + Path(__file__).stem)


def viscosity_for(points: int) -> float:
    """Return the viscosity giving the target resolution at the target dissipation."""
    largest = band_edge(DEALIASING.radius, points, LENGTH)
    kolmogorov_length = TARGET_RESOLUTION / largest
    return (kolmogorov_length**4 * TARGET_DISSIPATION) ** (1 / 3)


def initial_velocity_spectral(mesh: Mesh) -> torch.Tensor:
    """Return the random initial velocity, seeded, holding the initial energy."""
    wavenumbers = evaluate(ShellWavenumbers(), mesh)
    ratio = wavenumbers / LARGEST_FORCED_WAVENUMBER
    spectrum = ratio.pow(4).mul_(ratio.square().mul_(-2).exp_())
    largest = band_edge(DEALIASING.radius, mesh.points, mesh.length)
    spectrum.masked_fill_(wavenumbers > largest, 0.0)
    spectrum.mul_(INITIAL_ENERGY / (spectrum.sum() * wavenumbers[1]))
    generator = torch.Generator().manual_seed(VELOCITY_SEED)
    return flows.random_velocity_spectral(mesh, spectrum, generator)


def write_scales(mesh: Mesh, path: Path, viscosity: float) -> None:
    """Write the scales of a window to its ``scales`` group and log the window."""
    window = {
        name: value.to(mesh.device)
        for name, value in read_window_statistic(path).items()
    }
    injection, dissipation = (
        (window[f"mean/{name}"], window[f"standard_error/{name}"])
        for name in ("injection_rate", "dissipation_rate")
    )
    energy = Capture("energy", window["mean/fluctuation_kinetic_energy"])
    dissipation_rate = Capture("dissipation_rate", dissipation[0])
    reynolds_number = TaylorReynoldsNumber(energy, dissipation_rate, viscosity)
    resolution_number = Resolution(dissipation_rate, viscosity, DEALIASING.radius)
    reynolds = evaluate(reynolds_number, mesh)
    resolution = evaluate(resolution_number, mesh)
    write_window_group(
        path,
        "scales",
        {
            "taylor_reynolds_number": (reynolds_number, reynolds),
            "resolution": (resolution_number, resolution),
        },
    )
    logger.info(
        f"injection rate {injection[0].item():.5g} +- {injection[1].item():.2g}, "
        f"dissipation {dissipation[0].item():.5g} +- {dissipation[1].item():.2g}, "
        f"Re_lambda {reynolds.item():.4g}, kappa_max eta {resolution.item():.4g}"
    )


def main() -> None:
    """Run the flow on $N^3$ points, then write its time series and statistics."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("points", type=int, help="the number of points N")
    parser.add_argument("--output", type=Path)
    arguments = parser.parse_args()
    points: int = arguments.points
    output: Path = arguments.output or Path(f"forced_hit_{points}")
    configure_logging()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mesh = Mesh(points, LENGTH, 3, device=device)
    viscosity = viscosity_for(points)
    forcing = ForcingOrnsteinUhlenbeck(
        mesh,
        CORRELATION_TIME,
        AMPLITUDE,
        LARGEST_FORCED_WAVENUMBER,
        FORCING_SEED,
        name="forcing",
    )
    terms: dict[str, Term] = {
        "advection": AdvectionRotationalFormVector(DEALIASING, velocity=VELOCITY),
        "diffusion": Diffusion(viscosity),
        "forcing": forcing,
    }
    diffusive = [term for term in terms.values() if isinstance(term, DiffusiveTerm)]
    equation = Equation(VELOCITY, list(terms.values()), projection=Project)
    integrator = IFRK4(INITIAL_TIME_STEP, [CFLLimiter(VELOCITY, CFL_TARGET)])
    simulation = Simulation(mesh, [equation], integrator)
    state = simulation.state
    velocity = state[VELOCITY]
    contributions = {
        name: equation.contribution(term, state, state[TIME])
        for name, term in terms.items()
    }
    diffusivity = total([term.diffusivity(state) for term in diffusive])
    budgets = {
        name: BudgetSpectrum(velocity, contribution)
        for name, contribution in contributions.items()
    }
    series: Requests = {
        **energetics(mesh, velocity, viscosity, equation.tendency(state, state[TIME])),
        **time_stepping(velocity, diffusivity, integrator.proposed_time_step),
        **spectra(velocity, contributions),
        "fluctuation_kinetic_energy": FluctuationKineticEnergy(velocity),
        **{
            f"{name}_enstrophy_budget_spectrum": EnstrophyBudgetSpectrum(
                velocity, contribution
            )
            for name, contribution in contributions.items()
        },
        "injection_rate": Request(
            ShellIntegral(budgets["forcing"]), r"$\varepsilon_\mathrm{inj}$"
        ),
        "flux": Request(
            SpectralFlux(budgets["advection"]), r"$\Pi(\kappa)$", (WAVENUMBER,)
        ),
        "enstrophy_spectrum": EnstrophySpectrum(velocity),
        "helicity_spectrum": HelicitySpectrum(velocity),
        "reynolds_stress": ReynoldsStress(velocity),
        "reynolds_stress_spectrum": ReynoldsStressSpectrum(velocity),
    }
    parameters: Mapping[str, Mapping[str, float | int | str]] = {
        "equation": {
            "viscosity": viscosity,
            "target_dissipation": TARGET_DISSIPATION,
            "target_resolution": TARGET_RESOLUTION,
            "dealiasing_radius": DEALIASING.radius,
        },
        "forcing": {
            "correlation_time": CORRELATION_TIME,
            "amplitude": AMPLITUDE,
            "largest_forced_wavenumber": LARGEST_FORCED_WAVENUMBER,
            "seed": FORCING_SEED,
        },
        "initial_state": {
            "initial_energy": INITIAL_ENERGY,
            "velocity_seed": VELOCITY_SEED,
        },
        "time_stepping": {
            "integrator": "IFRK4",
            "cfl_target": CFL_TARGET,
            "initial_time_step": INITIAL_TIME_STEP,
        },
    }
    velocity_planes = planes(velocity, viscosity)
    outputs = Outputs(
        output,
        RunInfo(parameters),
        [
            Diagnostics(series, SERIES_INTERVAL),
            Diagnostics(velocity_planes, PLANES_INTERVAL),
        ],
    )
    simulation.run({VELOCITY: initial_velocity_spectral(mesh)}, END, outputs)
    gather(output, "time_series.h5", series)
    gather(output, "planes.h5", velocity_planes)

    statistics = output / "forced_hit_statistics.h5"
    if not statistics.exists():
        window_statistic(
            output,
            time_series="time_series",
            path=statistics,
            names=WINDOW,
            start=WINDOW_START,
            end=END,
            block_length=BLOCK_LENGTH,
        )
    write_scales(mesh, statistics, viscosity)
    export(
        output,
        ["time_series.h5", "planes.h5", statistics.name],
        case=Path(__file__).stem,
    )
    logger.info(f"finished at t = {END:.6g}")


if __name__ == "__main__":
    main()
