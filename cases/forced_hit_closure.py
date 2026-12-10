"""The run shared by the forced HIT cases with a stress closure."""

import argparse
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path

import torch

import forced_hit
from case import Case
from specflow.equation import Equation
from specflow.graph.expressions import Expression
from specflow.graph.state import State
from specflow.integrators import IFRK4, CFLLimiter, DiffusionLimiter
from specflow.logs import configure_logging
from specflow.mesh import Mesh
from specflow.numerics.distributions import Histogram, RawMoments
from specflow.numerics.spectral import Project
from specflow.outputs import Outputs, TimeSeries
from specflow.physics.kinematics import CFLNumber, DiffusionNumber
from specflow.simulation import Simulation
from specflow.terms import (
    AdvectionDivergenceFormVector,
    Diffusion,
    ForcingOrnsteinUhlenbeck,
    StressClosure,
)

DIFFUSION_TARGET = 0.1
VISCOSITY_BINS = 400


@dataclass(frozen=True)
class ClosureSetup:
    r"""A stress closure of forced HIT, with the molecular viscosity beside it.

    ``viscosity`` is the molecular viscosity of ``Diffusion`` and of the
    dissipation rate, ``dissipation`` the closure's dissipation rate, written as
    ``dissipation_name``, and the histogram of the closure's viscosity spans
    $\pm$ ``viscosity_bound``, so that its positive half, where the viscosity
    lies, holds half of its bins. ``viscous_requests``, unless None, returns further
    requests of ``Diffusion`` and the closure, written and kept in the window.
    """

    name: str
    description: str
    viscosity: Callable[[Mesh], float]
    closure: Callable[[Mesh], StressClosure]
    dissipation_name: str
    dissipation: Callable[[State, Mesh], Expression]
    viscosity_bound: float
    viscous_requests: (
        Callable[[State, Equation, Diffusion, StressClosure], Mapping[str, Expression]]
        | None
    ) = None


def build(
    setup: ClosureSetup,
    points: int,
    output: Path,
    device: torch.device = torch.device("cpu"),
    planes_interval: float = forced_hit.PLANES_INTERVAL,
    end: float = forced_hit.END,
) -> Case:
    """Return forced HIT with the closure of ``setup``, writing to ``output``.

    The planes are written every ``planes_interval`` and the run ends at ``end``.
    """
    name = setup.name
    mesh = Mesh(points, forced_hit.LENGTH, 3, device=device)
    molecular_viscosity = setup.viscosity(mesh)
    diffusion = Diffusion(molecular_viscosity)
    stress_closure = setup.closure(mesh)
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
        if setup.viscous_requests is None
        else setup.viscous_requests(state, equation, diffusion, stress_closure)
    )
    time_series = {
        **forced_hit.requests(state, equation, budget_terms, molecular_viscosity),
        **viscous,
        setup.dissipation_name: setup.dissipation(state, mesh),
        "viscosity_moments": RawMoments(viscosity_physical),
        "viscosity_counts": Histogram(
            viscosity_physical, setup.viscosity_bound, VISCOSITY_BINS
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
                planes_interval,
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
    initial = {forced_hit.VELOCITY: forced_hit.initial_velocity_spectral(mesh)}
    names = (
        *forced_hit.WINDOW,
        f"{name}_budget_spectrum",
        f"{name}_enstrophy_budget_spectrum",
        setup.dissipation_name,
        "viscosity_moments",
        "viscosity_counts",
        *viscous,
    )

    def analysis() -> None:
        forced_hit.analyze_window(
            mesh, output, names, molecular_viscosity, end, setup.dissipation_name
        )

    return Case(simulation, outputs, initial, end, analysis=analysis)


def main(setup: ClosureSetup) -> None:
    """Run the case of ``setup``, or resume it, then write and log its window."""
    parser = argparse.ArgumentParser(description=setup.description)
    parser.add_argument("points", type=int, help="the number of points N")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--planes-interval",
        type=float,
        default=forced_hit.PLANES_INTERVAL,
        metavar="DT",
    )
    parser.add_argument("--end", type=float, default=forced_hit.END, metavar="T")
    arguments = parser.parse_args()
    points: int = arguments.points
    output: Path = arguments.output or Path(f"forced_hit_{setup.name}_{points}")
    planes_interval: float = arguments.planes_interval
    end: float = arguments.end
    configure_logging()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    case = build(
        setup, points, output, device, planes_interval=planes_interval, end=end
    )
    if arguments.resume:
        case.resume()
    else:
        case.run()
    case.analyze()
