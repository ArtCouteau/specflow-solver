"""The run shared by the forced HIT cases with a stress closure."""

import argparse
from collections.abc import Callable, Mapping
from pathlib import Path

import torch

import forced_hit
from specflow.equation import Equation
from specflow.graph.expressions import Expression
from specflow.graph.state import State
from specflow.integrators import IFRK4, CFLLimiter, DiffusionLimiter
from specflow.logs import configure_logging
from specflow.mesh import Mesh
from specflow.numerics.distributions import Histogram, RawMoments
from specflow.numerics.spectral import Project
from specflow.outputs import TIME_STATISTICS_NAME, Outputs, TimeSeries
from specflow.physics.kinematics import CFLNumber, DiffusionNumber
from specflow.processing.statistics import window_statistic
from specflow.simulation import Simulation
from specflow.terms import (
    AdvectionDivergenceFormVector,
    Diffusion,
    ForcingOrnsteinUhlenbeck,
    StressClosure,
)

DIFFUSION_TARGET = 0.1
VISCOSITY_BINS = 400


def run(
    description: str,
    name: str,
    viscosity: Callable[[Mesh], float],
    closure: Callable[[Mesh], StressClosure],
    dissipation_name: str,
    dissipation: Callable[[State, Mesh], Expression],
    viscosity_bound: float,
    viscous_requests: Callable[
        [State, Equation, Diffusion, StressClosure], Mapping[str, Expression]
    ]
    | None = None,
) -> None:
    r"""Run forced HIT with ``closure`` of ``name``, or resume it, and log its window.

    ``viscosity`` is the molecular viscosity of ``Diffusion`` and of the dissipation
    rate, ``dissipation`` the closure's dissipation rate, written as
    ``dissipation_name``, and the histogram of the closure's viscosity spans
    $\pm$ ``viscosity_bound``, so that its positive half, where the viscosity
    lies, holds half of its bins. ``viscous_requests``, unless None, returns further
    requests of ``Diffusion`` and the closure, written and kept in the window.
    """
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("points", type=int, help="the number of points N")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--resume", action="store_true")
    arguments = parser.parse_args()
    points: int = arguments.points
    output: Path = arguments.output or Path(f"forced_hit_{name}_{points}")
    configure_logging()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mesh = Mesh(points, forced_hit.LENGTH, 3, device=device)
    molecular_viscosity = viscosity(mesh)
    diffusion = Diffusion(molecular_viscosity)
    stress_closure = closure(mesh)
    advection = AdvectionDivergenceFormVector(
        forced_hit.DEALIASED_PRODUCT,
        variable=forced_hit.VELOCITY,
        velocity=forced_hit.VELOCITY,
    )
    forcing = ForcingOrnsteinUhlenbeck(
        mesh,
        forced_hit.CORRELATION_TIME,
        forced_hit.AMPLITUDE,
        forced_hit.LARGEST_FORCED_WAVENUMBER,
        forced_hit.FORCING_SEED,
        name=forced_hit.FORCING,
    )
    equation = Equation(
        forced_hit.VELOCITY,
        [diffusion, advection, forcing, stress_closure],
        projection=Project,
    )
    budget_terms = {
        "advection": advection,
        "diffusion": diffusion,
        "forcing": forcing,
        name: stress_closure,
    }
    integrator = IFRK4(
        forced_hit.INITIAL_TIME_STEP,
        [
            CFLLimiter(forced_hit.VELOCITY, forced_hit.CFL_TARGET),
            DiffusionLimiter([stress_closure], DIFFUSION_TARGET),
        ],
    )
    simulation = Simulation(mesh, [equation], integrator)
    state = simulation.state
    velocity = state[forced_hit.VELOCITY]
    viscosity_physical = stress_closure.viscosity_physical(state)
    viscous = (
        {}
        if viscous_requests is None
        else viscous_requests(state, equation, diffusion, stress_closure)
    )
    time_series = {
        **forced_hit.requests(state, equation, budget_terms, molecular_viscosity),
        **viscous,
        dissipation_name: dissipation(state, mesh),
        "viscosity_moments": RawMoments(viscosity_physical),
        "viscosity_counts": Histogram(
            viscosity_physical, viscosity_bound, VISCOSITY_BINS
        ),
    }
    interval = forced_hit.SNAPSHOT_INTERVAL
    outputs = Outputs(
        output,
        interval,
        {
            forced_hit.TIME_SERIES: TimeSeries(time_series, interval),
            forced_hit.PLANES: TimeSeries(
                forced_hit.planes(state, molecular_viscosity),
                forced_hit.PLANES_INTERVAL,
            ),
            "cfl_number": TimeSeries(
                {"cfl_number": CFLNumber(velocity, integrator.proposed_time_step)},
                interval,
            ),
            "diffusion_number": TimeSeries(
                {
                    "diffusion_number": DiffusionNumber(
                        stress_closure.diffusivity(state),
                        integrator.proposed_time_step,
                    )
                },
                interval,
            ),
        },
    )
    if arguments.resume:
        simulation.resume(forced_hit.END, outputs)
    else:
        initial = forced_hit.initial_velocity_spectral(mesh)
        simulation.run({forced_hit.VELOCITY: initial}, forced_hit.END, outputs)

    statistics = output / TIME_STATISTICS_NAME
    if not statistics.exists():
        window_statistic(
            output,
            time_series=forced_hit.TIME_SERIES,
            path=statistics,
            names=(
                *forced_hit.WINDOW,
                f"{name}_budget_spectrum",
                f"{name}_enstrophy_budget_spectrum",
                dissipation_name,
                "viscosity_moments",
                "viscosity_counts",
                *viscous,
            ),
            start=forced_hit.WINDOW_START,
            end=forced_hit.END,
            block_length=forced_hit.BLOCK_LENGTH,
        )
    forced_hit.log_window(mesh, statistics, molecular_viscosity, dissipation_name)
