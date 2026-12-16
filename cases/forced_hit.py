"""Homogeneous isotropic turbulence forced at its largest scales."""

import argparse
import logging
import math
from collections.abc import Mapping, Sequence
from pathlib import Path

import h5py
import torch

from case import Case
from specflow.equation import Equation
from specflow.graph import TIME, State
from specflow.graph.expressions import Expression, Capture
from specflow.graph.labelled import Labelled
from specflow.graph.plan import Plan, evaluate
from specflow.integrators import IFRK4, CFLLimiter
from specflow.logs import configure_logging
from specflow.mesh import Mesh
from specflow.numerics.dealiasing import TwoThirdsRule
from specflow.numerics.distributions import RawMoments, StandardizedMoments, histogram
from specflow.numerics.spectral import Project, ToPhysical, band_edge, plane
from specflow.numerics.shells import (
    ShellCounts,
    ShellIntegral,
    ShellWavenumbers,
    SpectralFlux,
    logarithmic_bands,
)
from specflow.outputs import TIME_STATISTICS_NAME, Outputs, TimeSeries
from specflow.physics import flows
from specflow.physics.energetics import (
    DissipationPhysical,
    DissipationRate,
    Enstrophy,
    EnstrophyPhysical,
    EnstrophyRate,
    FluctuationKineticEnergy,
    Helicity,
    KineticEnergy,
    KineticEnergyRate,
    ReynoldsStress,
)
from specflow.physics.kinematics import (
    LongitudinalDerivativesPhysical,
    StrainRateTensorPhysical,
    VorticitySpectral,
)
from specflow.physics.scales import Resolution, TaylorReynoldsNumber
from specflow.physics.spectra import (
    BudgetSpectrum,
    EnergySpectrum,
    EnstrophyBudgetSpectrum,
    EnstrophySpectrum,
    HelicitySpectrum,
    ReynoldsStressSpectrum,
)
from specflow.physics.triads import (
    EdqnmModeToModeTransfer,
    EdqnmShellToShellTransfer,
    Efficiency,
    mode_to_mode_potential,
    mode_to_mode_transfer,
    mode_to_shell_potential,
    mode_to_shell_transfer,
    shell_to_shell_transfer,
)
from specflow.processing.statistics import (
    read_window_statistic,
    window_statistic,
    write_window_group,
)
from specflow.run_info import RunInfo
from specflow.simulation import Simulation
from specflow.terms import (
    AdvectionRotationalFormVector,
    Diffusion,
    ForcingOrnsteinUhlenbeck,
    Term,
)

VELOCITY = "velocity"
FORCING = "forcing"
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
SNAPSHOT_INTERVAL = LARGE_EDDY_TIME / 2
WINDOW_START = 10 * LARGE_EDDY_TIME
END = WINDOW_START + 20 * LARGE_EDDY_TIME
BLOCK_LENGTH = 4
TIME_SERIES = "time_series"
LABELS = ("band_edges", "sampled_wavenumbers")
PLANES = "planes"
PLANES_INTERVAL = LARGE_EDDY_TIME
DERIVATIVE_BOUND = 20.0
DERIVATIVE_BINS = 200
BAND_RATIO = 2**0.5
SAMPLED_WAVENUMBERS = ((4, 0, 0), (8, 0, 0), (16, 0, 0))
MODE_TO_MODE_NAMES = (
    "mode_to_mode_transfer",
    "mode_to_mode_potential",
    "mode_to_shell_transfer",
    "mode_to_shell_potential",
)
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
    "energy_spectrum",
    "enstrophy_spectrum",
    "helicity_spectrum",
    "reynolds_stress",
    "reynolds_stress_spectrum",
    *(f"{term}_budget_spectrum" for term in BUDGET_TERMS),
    *(f"{term}_enstrophy_budget_spectrum" for term in BUDGET_TERMS),
    "longitudinal_derivative_moments",
    "longitudinal_derivative_counts",
)

logger = logging.getLogger("specflow.cases." + Path(__file__).stem)


def derived_viscosity(points: int, length: float) -> float:
    """Return the viscosity giving the target resolution at the target dissipation.

    It is that of ``points`` points per side of a domain of side ``length``.
    """
    largest = band_edge(DEALIASING.radius, points, length)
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


def requests(
    state: State,
    equation: Equation,
    budget_terms: Mapping[str, Term],
    viscosity: float,
) -> dict[str, Expression | Labelled]:
    """Return the requests of the scalars time series, by dataset name."""
    velocity = state[VELOCITY]
    budgets = {
        name: BudgetSpectrum(velocity, equation.contribution(term, state, state[TIME]))
        for name, term in budget_terms.items()
    }
    enstrophy_budgets = {
        name: EnstrophyBudgetSpectrum(
            velocity, equation.contribution(term, state, state[TIME])
        )
        for name, term in budget_terms.items()
    }
    tendency = equation.tendency(state, state[TIME])
    derivatives_physical = LongitudinalDerivativesPhysical(velocity)
    moments = RawMoments(derivatives_physical)
    return {
        "kinetic_energy": KineticEnergy(velocity),
        "fluctuation_kinetic_energy": FluctuationKineticEnergy(velocity),
        "dissipation_rate": DissipationRate(velocity, viscosity),
        "enstrophy": Enstrophy(velocity),
        "enstrophy_rate": EnstrophyRate(velocity, tendency),
        "helicity": Helicity(velocity),
        "kinetic_energy_rate": KineticEnergyRate(velocity, tendency),
        **{f"{name}_budget_spectrum": budget for name, budget in budgets.items()},
        **{
            f"{name}_enstrophy_budget_spectrum": budget
            for name, budget in enstrophy_budgets.items()
        },
        "injection_rate": ShellIntegral(budgets["forcing"]),
        "flux": SpectralFlux(budgets["advection"]),
        "shell_wavenumbers": ShellWavenumbers(),
        "shell_counts": ShellCounts(),
        "energy_spectrum": EnergySpectrum(velocity),
        "enstrophy_spectrum": EnstrophySpectrum(velocity),
        "helicity_spectrum": HelicitySpectrum(velocity),
        "reynolds_stress": ReynoldsStress(velocity),
        "reynolds_stress_spectrum": ReynoldsStressSpectrum(velocity),
        "longitudinal_derivative_moments": moments,
        "longitudinal_derivative_standardized_moments": StandardizedMoments(moments),
        "longitudinal_derivative_counts": histogram(
            derivatives_physical, DERIVATIVE_BOUND, DERIVATIVE_BINS
        ),
    }


def run_info(
    viscosity: float,
    closure: Mapping[str, float | int | str] | None = None,
    diffusion_target: float | None = None,
) -> RunInfo:
    """Return the run info of forced HIT, with the family of a closure if given."""
    parameters: dict[str, Mapping[str, float | int | str]] = {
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
            **(
                {}
                if diffusion_target is None
                else {"diffusion_target": diffusion_target}
            ),
        },
    }
    if closure is not None:
        parameters["closure"] = closure
    return RunInfo(parameters)


def planes(state: State, viscosity: float) -> dict[str, Expression | Labelled]:
    """Return the requests of the planes time series, by dataset name."""
    velocity = state[VELOCITY]
    vorticity_physical = ToPhysical(VorticitySpectral(velocity))
    strain_physical = StrainRateTensorPhysical(velocity)
    fields: dict[str, Expression] = {
        "velocity": ToPhysical(velocity),
        "vorticity": vorticity_physical,
        "dissipation": DissipationPhysical(strain_physical, viscosity),
        "enstrophy": EnstrophyPhysical(vorticity_physical),
    }
    return {f"{name}_plane": plane(field) for name, field in fields.items()}


def log_window(
    mesh: Mesh, path: Path, viscosity: float, closure_dissipation: str | None = None
) -> None:
    """Write the scales of a window to its ``scales`` group and log the window."""
    window = {
        name: value.to(mesh.device)
        for name, value in read_window_statistic(path).items()
    }
    parts = ["dissipation_rate"]
    if closure_dissipation is not None:
        parts.append(closure_dissipation)
    injection, *dissipations = (
        (window[f"mean/{name}"], window[f"standard_error/{name}"])
        for name in ("injection_rate", *parts)
    )
    total = torch.stack([mean for mean, _ in dissipations]).sum(dim=0)
    energy = Capture("energy", window["mean/fluctuation_kinetic_energy"])
    dissipation_rate = Capture("dissipation_rate", total)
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
        f"dissipation {total.item():.5g} ({shares}), "
        f"Re_lambda {reynolds.item():.4g}, kappa_max eta {resolution.item():.4g}, "
        f"longitudinal derivative skewness {skewness.item():.4g}"
    )


def build(
    points: int, output: Path, device: torch.device = torch.device("cpu")
) -> Case:
    """Return the case on ``points`` points per side, writing to ``output``."""
    mesh = Mesh(points, LENGTH, 3, device=device)
    viscosity = derived_viscosity(mesh.points, mesh.length)
    diffusion = Diffusion(viscosity)
    advection = AdvectionRotationalFormVector(DEALIASING, velocity=VELOCITY)
    forcing = ForcingOrnsteinUhlenbeck(
        mesh,
        CORRELATION_TIME,
        AMPLITUDE,
        LARGEST_FORCED_WAVENUMBER,
        FORCING_SEED,
        name=FORCING,
    )
    equation = Equation(VELOCITY, [diffusion, advection, forcing], projection=Project)
    budget_terms = {"advection": advection, "diffusion": diffusion, "forcing": forcing}
    integrator = IFRK4(INITIAL_TIME_STEP, [CFLLimiter(VELOCITY, CFL_TARGET)])
    simulation = Simulation(mesh, [equation], integrator)
    state = simulation.state
    time_series = requests(state, equation, budget_terms, viscosity)
    bands = logarithmic_bands(BAND_RATIO, mesh)
    wavenumbers = resolved_wavenumbers(mesh.points)
    time_series["shell_to_shell_transfer"] = shell_to_shell_transfer(
        state[VELOCITY], bands, DEALIASING
    )
    time_series["band_edges"] = Capture(
        "band_edges", torch.tensor(bands, device=mesh.device)
    )
    if wavenumbers:
        time_series |= mode_to_mode_requests(state, wavenumbers, mesh)
    outputs = Outputs(
        output,
        SNAPSHOT_INTERVAL,
        run_info(viscosity),
        {
            TIME_SERIES: TimeSeries(time_series, SNAPSHOT_INTERVAL),
            PLANES: TimeSeries(planes(state, viscosity), PLANES_INTERVAL),
        },
    )

    def initial() -> dict[str, torch.Tensor]:
        return {VELOCITY: initial_velocity_spectral(mesh)}

    def analysis() -> None:
        held = held_names(output / f"{TIME_SERIES}.h5", (*MODE_TO_MODE_NAMES, *LABELS))
        extra = ("shell_to_shell_transfer", *held)
        analyze_window(mesh, output, (*WINDOW, *extra), viscosity)
        path = output / TIME_STATISTICS_NAME
        write_edqnm(mesh, path, bands, wavenumbers, viscosity)
        write_efficiency(mesh, path)

    return Case(simulation, outputs, initial, END, analysis=analysis)


def mode_to_mode_requests(
    state: State, wavenumbers: tuple[tuple[int, int, int], ...], mesh: Mesh
) -> dict[str, Expression | Labelled]:
    """Return the requests of the maps of ``wavenumbers``, by dataset name."""
    velocity = state[VELOCITY]
    return {
        "mode_to_mode_transfer": mode_to_mode_transfer(velocity, wavenumbers),
        "mode_to_mode_potential": mode_to_mode_potential(velocity, wavenumbers),
        "mode_to_shell_transfer": mode_to_shell_transfer(velocity, wavenumbers),
        "mode_to_shell_potential": mode_to_shell_potential(velocity, wavenumbers),
        "sampled_wavenumbers": Capture(
            "sampled_wavenumbers", torch.tensor(wavenumbers, device=mesh.device)
        ),
    }


def resolved_wavenumbers(points: int) -> tuple[tuple[int, int, int], ...]:
    """Return the sampled wavenumbers below Nyquist on ``points`` points."""
    return tuple(
        wavenumber
        for wavenumber in SAMPLED_WAVENUMBERS
        if all(2 * abs(n) < points for n in wavenumber)
    )


def held_names(path: Path, names: Sequence[str]) -> tuple[str, ...]:
    """Return those of ``names`` the time-series file at ``path`` holds."""
    with h5py.File(path, "r") as series:
        return tuple(name for name in names if name in series)


def analyze_window(
    mesh: Mesh,
    output: Path,
    names: Sequence[str],
    viscosity: float,
    closure_dissipation: str | None = None,
) -> None:
    """Write the window statistic of ``names`` unless it exists, and log it."""
    statistics = output / TIME_STATISTICS_NAME
    if not statistics.exists():
        window_statistic(
            output,
            time_series=TIME_SERIES,
            path=statistics,
            names=names,
            start=WINDOW_START,
            end=END,
            block_length=BLOCK_LENGTH,
        )
    log_window(mesh, statistics, viscosity, closure_dissipation)


def write_edqnm(
    mesh: Mesh,
    path: Path,
    bands: tuple[int, ...],
    wavenumbers: tuple[tuple[int, int, int], ...],
    viscosity: float,
) -> None:
    """Write the EDQNM estimates of a window's mean spectrum to its ``edqnm`` group."""
    window = read_window_statistic(path)
    spectrum = Capture(
        "energy_spectrum", window["mean/energy_spectrum"].to(mesh.device)
    )
    estimates: dict[str, Expression] = {
        "shell_to_shell_transfer": EdqnmShellToShellTransfer(spectrum, bands, viscosity)
    }
    if wavenumbers:
        estimates["mode_to_mode_transfer"] = EdqnmModeToModeTransfer(
            spectrum, wavenumbers, viscosity
        )
    write_window_group(path, "edqnm", Plan(estimates, mesh, name="edqnm").evaluate({}))


def write_efficiency(mesh: Mesh, path: Path) -> None:
    """Write the efficiencies of a window's means to its ``efficiency`` group."""
    window = read_window_statistic(path)
    if not all(f"mean/{name}" in window for name in MODE_TO_MODE_NAMES):
        return

    def mean(name: str) -> Capture:
        return Capture(name, window[f"mean/{name}"].to(mesh.device))

    efficiencies = {
        "mode_to_mode": Efficiency(
            mean("mode_to_mode_transfer"), mean("mode_to_mode_potential")
        ),
        "mode_to_shell": Efficiency(
            mean("mode_to_shell_transfer"), mean("mode_to_shell_potential")
        ),
    }
    write_window_group(
        path, "efficiency", Plan(efficiencies, mesh, name="efficiency").evaluate({})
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
    configure_logging()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    case = build(points, output, device)
    if arguments.resume:
        case.resume()
    else:
        case.run()
    case.analyze()


if __name__ == "__main__":
    main()
