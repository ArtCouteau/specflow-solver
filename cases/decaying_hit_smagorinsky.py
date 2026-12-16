"""Decaying grid turbulence of Comte-Bellot and Corrsin (1971), with Smagorinsky."""

import argparse
import logging
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import torch

from specflow.equation import Equation
from specflow.graph.expressions import total
from specflow.graph.plan import evaluate
from specflow.graph.state import TIME
from specflow.integrators import IFRK4, CFLLimiter, DiffusionLimiter
from specflow.logs import configure_logging
from specflow.mesh import Mesh
from specflow.numerics.dealiasing import TwoThirdsRule
from specflow.numerics.shells import ShellWavenumbers
from specflow.numerics.spectral import Project, SphericalMask, band_edge
from specflow.outputs import Outputs, TimeSeries
from specflow.physics import flows
from specflow.request_sets import Requests, energetics, scales, spectra, time_stepping
from specflow.run_info import RunInfo
from specflow.simulation import Simulation
from specflow.terms import (
    AdvectionRotationalFormVector,
    Diffusion,
    DiffusiveTerm,
    StressClosureSmagorinsky,
    Term,
)

VELOCITY = "velocity"
GRID_MESH = 5.08
SPEED = 1000.0
MESH_REYNOLDS = 34000
VISCOSITY = SPEED * GRID_MESH / MESH_REYNOLDS
LENGTH = 11 * GRID_MESH
TIME_UNIT = GRID_MESH / SPEED
INITIAL_STATION = 42
END_STATION = 171
START = INITIAL_STATION * TIME_UNIT
END = END_STATION * TIME_UNIT
LOW_WAVENUMBER_POWER = 4
VELOCITY_SEED = 0
CFL_TARGET = 0.5
DIFFUSION_TARGET = 0.5
SMAGORINSKY_COEFFICIENT = 0.17
INITIAL_TIME_STEP = 1e-3
SNAPSHOT_INTERVAL = 50 * TIME_UNIT
REQUESTS_INTERVAL = TIME_UNIT
INITIAL_WAVENUMBERS = (
    0.20,
    0.25,
    0.30,
    0.40,
    0.50,
    0.70,
    1.00,
    1.50,
    2.00,
    2.50,
    3.00,
    4.00,
    6.00,
    8.00,
    10.00,
    12.50,
    15.00,
    17.50,
    20.00,
)
INITIAL_SPECTRUM = (
    129.0,
    230.0,
    322.0,
    435.0,
    457.0,
    380.0,
    270.0,
    168.0,
    120.0,
    89.0,
    70.3,
    47.0,
    24.7,
    12.6,
    7.42,
    3.96,
    2.33,
    1.34,
    0.80,
)

logger = logging.getLogger("specflow.cases." + Path(__file__).stem)


def initial_spectrum(mesh: Mesh) -> torch.Tensor:
    r"""Return the measured $E$ of station 42 on the shells to $\kappa_\text{max}$."""
    wavenumbers = evaluate(ShellWavenumbers(), mesh).cpu().numpy()
    edge = band_edge(TwoThirdsRule.radius, mesh.points, mesh.length)
    kept = (wavenumbers > 0) & (wavenumbers <= edge)
    shells = wavenumbers[kept]
    low, high = INITIAL_WAVENUMBERS[0], INITIAL_WAVENUMBERS[-1]
    if shells.max() > high:
        raise ValueError(f"shells up to {shells.max()} lie beyond the data at {high}")
    logarithms = np.interp(
        np.log(shells), np.log(INITIAL_WAVENUMBERS), np.log(INITIAL_SPECTRUM)
    )
    below = INITIAL_SPECTRUM[0] * (shells / low) ** LOW_WAVENUMBER_POWER
    spectrum = np.zeros_like(wavenumbers)
    spectrum[kept] = np.where(shells < low, below, np.exp(logarithms))
    return torch.from_numpy(spectrum)


def main() -> None:
    """Run the decay on $N^3$ points, or resume it from its latest snapshot."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("points", type=int, help="the number of points N")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--resume", action="store_true")
    arguments = parser.parse_args()
    points: int = arguments.points
    output: Path = arguments.output or Path(f"decaying_hit_smagorinsky_{points}")
    configure_logging()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mesh = Mesh(points, LENGTH, 3, device=device)
    terms: dict[str, Term] = {
        "diffusion": Diffusion(VISCOSITY),
        "advection": AdvectionRotationalFormVector(TwoThirdsRule, velocity=VELOCITY),
        "closure": StressClosureSmagorinsky(
            velocity=VELOCITY,
            coefficient=SMAGORINSKY_COEFFICIENT,
            width=LENGTH / (TwoThirdsRule.radius * points),
            filter_spectral=SphericalMask(TwoThirdsRule.radius),
        ),
    }
    diffusive = [term for term in terms.values() if isinstance(term, DiffusiveTerm)]
    equation = Equation(VELOCITY, list(terms.values()), projection=Project)
    integrator = IFRK4(
        INITIAL_TIME_STEP,
        [
            CFLLimiter(VELOCITY, CFL_TARGET),
            DiffusionLimiter(diffusive, DIFFUSION_TARGET),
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
    series: Requests = {
        **energetics(mesh, velocity, VISCOSITY, equation.tendency(state, state[TIME])),
        **scales(velocity, VISCOSITY, TwoThirdsRule.radius),
        **time_stepping(velocity, diffusivity, integrator.proposed_time_step),
        **spectra(velocity, contributions),
    }
    parameters: Mapping[str, Mapping[str, float | int | str]] = {
        "equation": {
            "viscosity": VISCOSITY,
            "grid_mesh": GRID_MESH,
            "mesh_reynolds_number": MESH_REYNOLDS,
            "speed": SPEED,
            "dealiasing_radius": TwoThirdsRule.radius,
        },
        "initial_state": {
            "initial_station": INITIAL_STATION,
            "low_wavenumber_power": LOW_WAVENUMBER_POWER,
            "velocity_seed": VELOCITY_SEED,
        },
        "time_stepping": {
            "integrator": "IFRK4",
            "cfl_target": CFL_TARGET,
            "diffusion_target": DIFFUSION_TARGET,
            "initial_time_step": INITIAL_TIME_STEP,
        },
        "closure": {
            "name": "smagorinsky",
            "coefficient": SMAGORINSKY_COEFFICIENT,
        },
    }
    outputs = Outputs(
        output,
        SNAPSHOT_INTERVAL,
        RunInfo(parameters),
        {"time_series": TimeSeries(series, REQUESTS_INTERVAL)},
    )
    if arguments.resume:
        simulation.resume(END, outputs)
    else:
        generator = torch.Generator().manual_seed(VELOCITY_SEED)
        initial = flows.random_velocity_spectral(
            mesh, initial_spectrum(mesh), generator
        )
        simulation.run({VELOCITY: initial}, END, outputs, START)
    logger.info(f"finished at t = {END:.6g} s")


if __name__ == "__main__":
    main()
