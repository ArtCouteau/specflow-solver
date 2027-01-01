"""2D turbulence forced in a band of intermediate scales, for a dual cascade."""

import argparse
import math
from collections.abc import Mapping
from pathlib import Path

import torch

from specflow.equation import Equation
from specflow.graph.expressions import Constant
from specflow.graph.requests import Request
from specflow.graph.state import TIME, State
from specflow.integrators import IFRK4, TimeStepLimiter
from specflow.logs import configure_logging, log_window_statistics
from specflow.mesh import Mesh
from specflow.numerics.dealiasing import TwoThirdsRule
from specflow.numerics.shells import WAVENUMBER, ShellIntegral, SpectralFlux
from specflow.numerics.spectral import Project, band_edge
from specflow.outputs import Diagnostics, Outputs, Restart, gather
from specflow.physics.kinematics import CFLRate
from specflow.physics.spectra import (
    BudgetSpectrum,
    EnstrophyBudgetSpectrum,
    EnstrophySpectrum,
)
from specflow.processing.export import export
from specflow.processing.relative import write_relative_flux
from specflow.processing.statistics import read_window_statistic, window_statistic
from specflow.request_sets import Requests, energetics, spectra, time_stepping
from specflow.run_info import RunInfo
from specflow.simulation import Simulation
from specflow.terms import (
    AdvectionDivergenceFormVector,
    Diffusion,
    Drag,
    ForcingOrnsteinUhlenbeck,
    Term,
)

VELOCITY = "velocity"
DEALIASING = TwoThirdsRule
LENGTH = 2 * math.pi
SMALLEST_FORCED_WAVENUMBER = 30 * 2 * math.pi / LENGTH
LARGEST_FORCED_WAVENUMBER = 34 * 2 * math.pi / LENGTH
TARGET_INJECTION = 0.1
ARREST_WAVENUMBER = 2 * 2 * math.pi / LENGTH
TARGET_RESOLUTION = 1.0
DRAG = (ARREST_WAVENUMBER**2 * TARGET_INJECTION) ** (1 / 3)
DRAG_TIME = 1 / DRAG
CORRELATION_TIME = DRAG_TIME / 20
AMPLITUDE = math.sqrt(TARGET_INJECTION / CORRELATION_TIME)
FORCING_SEED = 0
CFL_TARGET = 0.5
INITIAL_TIME_STEP = 1e-3
SERIES_INTERVAL = DRAG_TIME / 4
RESTART_INTERVAL = 10 * DRAG_TIME
WINDOW_START = 20 * DRAG_TIME
END = WINDOW_START + 5 * DRAG_TIME
BLOCK_LENGTH = 4
BUDGET_TERMS = ("advection", "diffusion", "drag", "forcing")
WINDOW = (
    "kinetic_energy",
    "enstrophy",
    "kinetic_energy_rate",
    "enstrophy_rate",
    "injection_rate",
    "enstrophy_injection_rate",
    "dissipation_rate",
    "drag_dissipation_rate",
    "energy_spectrum",
    "enstrophy_spectrum",
    *(f"{term}_budget_spectrum" for term in BUDGET_TERMS),
    *(f"{term}_enstrophy_budget_spectrum" for term in BUDGET_TERMS),
    "flux",
    "enstrophy_flux",
)
RATES = (
    ("Injection rate", "injection_rate"),
    ("Dissipation", "dissipation_rate"),
    ("Drag dissipation", "drag_dissipation_rate"),
    ("Enstrophy injection rate", "enstrophy_injection_rate"),
)


def viscosity_for(points: int) -> float:
    r"""Return the viscosity giving $\kappa_\text{max} \eta_\omega$ its target."""
    largest = band_edge(DEALIASING.radius, points, LENGTH)
    dissipation_length = TARGET_RESOLUTION / largest
    enstrophy_injection = LARGEST_FORCED_WAVENUMBER**2 * TARGET_INJECTION
    return (dissipation_length**6 * enstrophy_injection) ** (1 / 3)


def log_window(path: Path) -> None:
    """Log the window means of the injection and dissipation rates."""
    window = read_window_statistic(path)
    log_window_statistics(
        WINDOW_START,
        END,
        [
            (
                quantity,
                window[f"mean/{name}"].item(),
                window[f"standard_error/{name}"].item(),
            )
            for quantity, name in RATES
        ],
    )


def main() -> None:
    """Run the flow from rest on $N^2$ points, then write its series and statistics."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("points", type=int, help="the number of points N")
    parser.add_argument("--output", type=Path)
    arguments = parser.parse_args()
    points: int = arguments.points
    output: Path = arguments.output or Path(f"forced_2d_turbulence_{points}")
    configure_logging()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mesh = Mesh(points, LENGTH, 2, device=device)
    viscosity = viscosity_for(points)
    forcing = ForcingOrnsteinUhlenbeck(
        mesh,
        CORRELATION_TIME,
        AMPLITUDE,
        LARGEST_FORCED_WAVENUMBER,
        FORCING_SEED,
        name="forcing",
        smallest_wavenumber=SMALLEST_FORCED_WAVENUMBER,
    )
    terms: dict[str, Term] = {
        "advection": AdvectionDivergenceFormVector(
            DEALIASING, variable=VELOCITY, velocity=VELOCITY
        ),
        "diffusion": Diffusion(viscosity),
        "drag": Drag(DRAG),
        "forcing": forcing,
    }
    equation = Equation(VELOCITY, list(terms.values()), projection=Project)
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
        for name, term in terms.items()
    }
    budgets = {
        name: BudgetSpectrum(velocity, contribution)
        for name, contribution in contributions.items()
    }
    enstrophy_budgets = {
        name: EnstrophyBudgetSpectrum(velocity, contribution)
        for name, contribution in contributions.items()
    }
    series: Requests = {
        **energetics(mesh, velocity, viscosity, equation.tendency(state, state[TIME])),
        **time_stepping(velocity, Constant(viscosity), integrator.proposed_time_step),
        **spectra(velocity, contributions),
        "enstrophy_spectrum": EnstrophySpectrum(velocity),
        **{
            f"{name}_enstrophy_budget_spectrum": budget
            for name, budget in enstrophy_budgets.items()
        },
        "injection_rate": Request(
            ShellIntegral(budgets["forcing"]), r"$\varepsilon_\mathrm{inj}$"
        ),
        "enstrophy_injection_rate": Request(
            ShellIntegral(enstrophy_budgets["forcing"]), r"$\beta_\mathrm{inj}$"
        ),
        "drag_dissipation_rate": Request(
            -ShellIntegral(budgets["drag"]), r"$\varepsilon_\mu$"
        ),
        "flux": Request(
            SpectralFlux(budgets["advection"]), r"$\Pi(\kappa)$", (WAVENUMBER,)
        ),
        "enstrophy_flux": Request(
            SpectralFlux(enstrophy_budgets["advection"]),
            r"$\Pi_\Omega(\kappa)$",
            (WAVENUMBER,),
        ),
    }
    parameters: Mapping[str, Mapping[str, float | int | str]] = {
        "equation": {
            "viscosity": viscosity,
            "drag": DRAG,
            "target_injection": TARGET_INJECTION,
            "arrest_wavenumber": ARREST_WAVENUMBER,
            "target_resolution": TARGET_RESOLUTION,
            "dealiasing_radius": DEALIASING.radius,
        },
        "forcing": {
            "correlation_time": CORRELATION_TIME,
            "amplitude": AMPLITUDE,
            "smallest_forced_wavenumber": SMALLEST_FORCED_WAVENUMBER,
            "largest_forced_wavenumber": LARGEST_FORCED_WAVENUMBER,
            "seed": FORCING_SEED,
        },
        "window": {
            "start": WINDOW_START,
            "end": END,
            "block_length": BLOCK_LENGTH,
        },
        "time_stepping": {
            "integrator": "IFRK4",
            "cfl_target": CFL_TARGET,
            "initial_time_step": INITIAL_TIME_STEP,
        },
    }
    outputs = Outputs(
        output,
        RunInfo(parameters),
        [Diagnostics(series, SERIES_INTERVAL), Restart(RESTART_INTERVAL)],
    )
    rest = torch.zeros(
        (mesh.dimension, *mesh.spectral_shape),
        dtype=mesh.complex_dtype,
        device=mesh.device,
    )
    simulation.run({VELOCITY: rest}, END, outputs)
    gather(output, "time_series.h5", series)

    statistics = output / "forced_2d_turbulence_statistics.h5"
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
    log_window(statistics)
    write_relative_flux(
        statistics,
        mesh,
        "relative_flux",
        r"$\langle\Pi\rangle / \langle\varepsilon_\mathrm{inj}\rangle$",
        "flux",
        "injection_rate",
    )
    write_relative_flux(
        statistics,
        mesh,
        "relative_enstrophy_flux",
        r"$\langle\Pi_\Omega\rangle / \langle\beta_\mathrm{inj}\rangle$",
        "enstrophy_flux",
        "enstrophy_injection_rate",
    )
    export(output, ["time_series.h5", statistics.name])


if __name__ == "__main__":
    main()
