"""The $128^2$ forced 2D turbulence benchmark; run as a script, it rewrites its file."""

import math
import tempfile
from pathlib import Path

import h5py
import numpy as np
import torch

from fields import make_mesh
from specflow.equation import Equation
from specflow.graph.expressions import Constant
from specflow.graph.requests import Request
from specflow.graph.state import TIME, State
from specflow.integrators import IFRK4, TimeStepLimiter
from specflow.logs import configure_logging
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
from specflow.processing.time_series import TIME_SERIES, read_column
from specflow.request_sets import Requests, energetics, spectra, time_stepping
from specflow.run_info import RunInfo
from specflow.simulation import Simulation
from specflow.snapshots import code_commit
from specflow.terms import (
    AdvectionDivergenceFormVector,
    Diffusion,
    Drag,
    ForcingOrnsteinUhlenbeck,
    Term,
)

DATA = Path(__file__).resolve().parents[1] / "data"
BENCHMARK = DATA / "forced_2d_turbulence_128.dat"
VELOCITY = "velocity"
POINTS = 128
LENGTH = 2 * math.pi
SMALLEST_FORCED_WAVENUMBER = 30.0
LARGEST_FORCED_WAVENUMBER = 34.0
TARGET_INJECTION = 0.1
ARREST_WAVENUMBER = 2.0
TARGET_RESOLUTION = 1.0
DRAG = (ARREST_WAVENUMBER**2 * TARGET_INJECTION) ** (1 / 3)
CORRELATION_TIME = 1 / (20 * DRAG)
AMPLITUDE = math.sqrt(TARGET_INJECTION / CORRELATION_TIME)
FORCING_SEED = 0
CFL_TARGET = 0.5
INITIAL_TIME_STEP = 1e-3
RESTART_INTERVAL = 1.0
END = 5.0
INTERVAL = 0.25
COLUMNS = (
    "step",
    "time",
    "kinetic_energy",
    "enstrophy",
    "dissipation_rate",
    "drag_dissipation_rate",
    "injection_rate",
    "enstrophy_injection_rate",
    "kinetic_energy_rate",
    "enstrophy_rate",
)


def viscosity() -> float:
    r"""Return the viscosity giving $\kappa_\text{max} \eta_\omega$ its target."""
    largest = band_edge(TwoThirdsRule.radius, POINTS, LENGTH)
    dissipation_length = TARGET_RESOLUTION / largest
    enstrophy_injection = LARGEST_FORCED_WAVENUMBER**2 * TARGET_INJECTION
    return (dissipation_length**6 * enstrophy_injection) ** (1 / 3)


def run(output: Path) -> None:
    """Run the case from rest on $128^2$ points up to the end, writing to ``output``."""
    mesh = make_mesh(POINTS, 2, LENGTH)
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
            TwoThirdsRule, variable=VELOCITY, velocity=VELOCITY
        ),
        "diffusion": Diffusion(viscosity()),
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
    tendency = equation.tendency(state, state[TIME])
    series: Requests = {
        **energetics(mesh, velocity, viscosity(), tendency),
        **time_stepping(velocity, Constant(viscosity()), integrator.proposed_time_step),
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
    outputs = Outputs(
        output,
        RunInfo({"equation": {"viscosity": viscosity(), "drag": DRAG}}),
        [Diagnostics(series, INTERVAL), Restart(RESTART_INTERVAL)],
    )
    rest = torch.zeros((mesh.dimension, *mesh.spectral_shape), dtype=mesh.complex_dtype)
    simulation.run({VELOCITY: rest}, END, outputs)
    gather(output, f"{TIME_SERIES}.h5", series)


def read_time_series(output: Path) -> dict[str, torch.Tensor]:
    """Return the benchmark's columns of the time series a run wrote to ``output``."""
    with h5py.File(output / f"{TIME_SERIES}.h5", "r") as series:
        return {name: read_column(series, name) for name in COLUMNS}


def write(path: Path) -> None:
    """Run the benchmark and write its scalar rows to ``path``."""
    with tempfile.TemporaryDirectory() as directory:
        output = Path(directory)
        run(output)
        columns = read_time_series(output)
    rows = np.stack(
        [columns[name].numpy().astype(np.float64) for name in COLUMNS], axis=1
    )
    header = "\n".join(
        [
            "Forced 2D turbulence from rest, our own benchmark",
            f"points {POINTS}, length 2 pi, forced band ({SMALLEST_FORCED_WAVENUMBER}, "
            f"{LARGEST_FORCED_WAVENUMBER}], target injection {TARGET_INJECTION}, "
            f"arrest wavenumber {ARREST_WAVENUMBER}, target resolution "
            f"{TARGET_RESOLUTION}, forcing seed {FORCING_SEED}, IFRK4, "
            f"CFL target {CFL_TARGET}, initial time step {INITIAL_TIME_STEP}, "
            f"end {END}, requests interval {INTERVAL}",
            f"commit {code_commit() or 'unknown'}",
            " ".join(COLUMNS),
        ]
    )
    formats = ["%d"] + (len(COLUMNS) - 1) * ["%.17e"]
    np.savetxt(path, rows, fmt=formats, header=header)


def main() -> None:
    """Rewrite the benchmark file."""
    configure_logging()
    write(BENCHMARK)


if __name__ == "__main__":
    main()
