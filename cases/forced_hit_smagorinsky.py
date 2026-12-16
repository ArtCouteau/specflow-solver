"""Forced HIT with Smagorinsky's closure, at the viscosity of the $N = 128$ DNS."""

import argparse
import logging
import math
from collections.abc import Mapping
from pathlib import Path

import torch

from specflow.equation import Equation
from specflow.graph.expressions import Capture, total
from specflow.graph.plan import evaluate
from specflow.graph.state import TIME
from specflow.integrators import IFRK4, CFLLimiter, DiffusionLimiter
from specflow.logs import configure_logging
from specflow.mesh import Mesh
from specflow.numerics.dealiasing import TwoThirdsRule
from specflow.numerics.distributions import RawMoments, StandardizedMoments, histogram
from specflow.numerics.reductions import VolumeAverage
from specflow.numerics.shells import ShellIntegral, ShellWavenumbers, SpectralFlux
from specflow.numerics.spectral import Project, SphericalMask, band_edge
from specflow.outputs import TIME_STATISTICS_NAME, Outputs, TimeSeries
from specflow.physics import flows
from specflow.physics.energetics import FluctuationKineticEnergy, ReynoldsStress
from specflow.physics.kinematics import StrainRateTensorPhysical
from specflow.physics.rheology import (
    ResidualDissipationPhysical,
    SmagorinskyStressPhysical,
)
from specflow.physics.scales import Resolution, TaylorReynoldsNumber
from specflow.physics.spectra import (
    BudgetSpectrum,
    EnstrophyBudgetSpectrum,
    EnstrophySpectrum,
    HelicitySpectrum,
    ReynoldsStressSpectrum,
)
from specflow.processing.statistics import (
    read_window_statistic,
    window_statistic,
    write_window_group,
)
from specflow.request_sets import (
    Requests,
    derivative_statistics,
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
    StressClosureSmagorinsky,
    Term,
)

VELOCITY = "velocity"
DEALIASING = TwoThirdsRule
LENGTH = 2 * math.pi
LARGEST_FORCED_WAVENUMBER = 2 * 2 * math.pi / LENGTH
TARGET_DISSIPATION = 0.1
TARGET_RESOLUTION = 1.5
DNS_POINTS = 128
SMAGORINSKY_COEFFICIENT = 0.17
CORRELATION_TIME = 0.5
AMPLITUDE = 0.45
FORCING_SEED = 0
INITIAL_ENERGY = 0.5
VELOCITY_SEED = 1
LARGE_EDDY_TIME = 2.25
CFL_TARGET = 0.5
DIFFUSION_TARGET = 0.1
INITIAL_TIME_STEP = 1e-3
SNAPSHOT_INTERVAL = LARGE_EDDY_TIME / 2
PLANES_INTERVAL = LARGE_EDDY_TIME
WINDOW_START = 10 * LARGE_EDDY_TIME
END = WINDOW_START + 20 * LARGE_EDDY_TIME
BLOCK_LENGTH = 4
VISCOSITY_BOUND = 0.05
VISCOSITY_BINS = 400
BUDGET_TERMS = ("advection", "diffusion", "forcing", "smagorinsky")
WINDOW = (
    "energy",
    "fluctuation_kinetic_energy",
    "dissipation_rate",
    "residual_dissipation_rate",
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
    "longitudinal_derivative_moments",
    "longitudinal_derivative_counts",
    "viscosity_moments",
    "viscosity_counts",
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
    parts = ("dissipation_rate", "residual_dissipation_rate")
    injection, *dissipations = (
        (window[f"mean/{name}"], window[f"standard_error/{name}"])
        for name in ("injection_rate", *parts)
    )
    dissipation = torch.stack([mean for mean, _ in dissipations]).sum(dim=0)
    energy = Capture("energy", window["mean/fluctuation_kinetic_energy"])
    dissipation_rate = Capture("dissipation_rate", dissipation)
    reynolds = evaluate(TaylorReynoldsNumber(energy, dissipation_rate, viscosity), mesh)
    resolution = evaluate(
        Resolution(dissipation_rate, viscosity, DEALIASING.radius), mesh
    )
    moments = window["mean/longitudinal_derivative_moments"]
    standardized = evaluate(StandardizedMoments(Capture("moments", moments)), mesh)
    skewness = evaluate(
        StandardizedMoments(Capture("moments", moments.mean(dim=-1))), mesh
    )[2]
    write_window_group(
        path,
        "scales",
        {
            "taylor_reynolds_number": reynolds,
            "resolution": resolution,
            "longitudinal_derivative_standardized_moments": standardized,
            "longitudinal_derivative_skewness": skewness,
        },
    )
    shares = ", ".join(
        f"{name} {mean.item():.5g} +- {error.item():.2g}"
        for name, (mean, error) in zip(parts, dissipations, strict=True)
    )
    logger.info(
        f"injection rate {injection[0].item():.5g} +- {injection[1].item():.2g}, "
        f"dissipation {dissipation.item():.5g} ({shares}), "
        f"Re_lambda {reynolds.item():.4g}, kappa_max eta {resolution.item():.4g}, "
        f"longitudinal derivative skewness {skewness.item():.4g}"
    )


def main() -> None:
    """Run the flow on $N^3$ points, or resume it, then write its window statistic."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("points", type=int, help="the number of points N")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--resume", action="store_true")
    arguments = parser.parse_args()
    points: int = arguments.points
    output: Path = arguments.output or Path(f"forced_hit_smagorinsky_{points}")
    configure_logging()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mesh = Mesh(points, LENGTH, 3, device=device)
    viscosity = viscosity_for(DNS_POINTS)
    closure = StressClosureSmagorinsky(
        velocity=VELOCITY,
        coefficient=SMAGORINSKY_COEFFICIENT,
        width=LENGTH / points,
        filter_spectral=SphericalMask(DEALIASING.radius),
    )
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
        "smagorinsky": closure,
    }
    diffusive = [term for term in terms.values() if isinstance(term, DiffusiveTerm)]
    equation = Equation(VELOCITY, list(terms.values()), projection=Project)
    integrator = IFRK4(
        INITIAL_TIME_STEP,
        [
            CFLLimiter(VELOCITY, CFL_TARGET),
            DiffusionLimiter([closure], DIFFUSION_TARGET),
        ],
    )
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
    strain_physical = StrainRateTensorPhysical(velocity)
    stress_physical = SmagorinskyStressPhysical(
        strain_physical, SMAGORINSKY_COEFFICIENT, LENGTH / points
    )
    viscosity_physical = closure.viscosity_physical(state)
    series: Requests = {
        **energetics(velocity, viscosity, equation.tendency(state, state[TIME])),
        **time_stepping(velocity, diffusivity, integrator.proposed_time_step),
        **spectra(velocity, contributions),
        **derivative_statistics(velocity),
        "fluctuation_kinetic_energy": FluctuationKineticEnergy(velocity),
        **{
            f"{name}_enstrophy_budget_spectrum": EnstrophyBudgetSpectrum(
                velocity, contribution
            )
            for name, contribution in contributions.items()
        },
        "injection_rate": ShellIntegral(budgets["forcing"]),
        "flux": SpectralFlux(budgets["advection"]),
        "enstrophy_spectrum": EnstrophySpectrum(velocity),
        "helicity_spectrum": HelicitySpectrum(velocity),
        "reynolds_stress": ReynoldsStress(velocity),
        "reynolds_stress_spectrum": ReynoldsStressSpectrum(velocity),
        "residual_dissipation_rate": VolumeAverage(
            ResidualDissipationPhysical(stress_physical, strain_physical)
        ),
        "viscosity_moments": RawMoments(viscosity_physical),
        "viscosity_counts": histogram(
            viscosity_physical, VISCOSITY_BOUND, VISCOSITY_BINS
        ),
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
            "diffusion_target": DIFFUSION_TARGET,
            "initial_time_step": INITIAL_TIME_STEP,
        },
        "closure": {"name": "smagorinsky", "coefficient": SMAGORINSKY_COEFFICIENT},
    }
    outputs = Outputs(
        output,
        SNAPSHOT_INTERVAL,
        RunInfo(parameters),
        {
            "time_series": TimeSeries(series, SNAPSHOT_INTERVAL),
            "planes": TimeSeries(planes(velocity, viscosity), PLANES_INTERVAL),
        },
    )
    if arguments.resume:
        simulation.resume(END, outputs)
    else:
        simulation.run({VELOCITY: initial_velocity_spectral(mesh)}, END, outputs)

    statistics = output / TIME_STATISTICS_NAME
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
    logger.info(f"finished at t = {END:.6g}")


if __name__ == "__main__":
    main()
