"""The decaying 2D Taylor-Green vortex, checked against its exact solution."""

import argparse
import logging
import math
from pathlib import Path

import torch

from case import Case
from specflow.equation import Equation
from specflow.graph.expressions import Argument
from specflow.graph.plan import Plan
from specflow.integrators import IFRK4, CFLLimiter
from specflow.logs import configure_logging
from specflow.mesh import Mesh
from specflow.numerics.norms import RelativeErrorVector
from specflow.numerics.dealiasing import TwoThirdsRule
from specflow.numerics.spectral import Project
from specflow.outputs import Outputs, TimeSeries
from specflow.physics import flows
from specflow.graph.state import TIME
from specflow.physics.energetics import (
    DissipationRate,
    KineticEnergy,
    KineticEnergyRate,
)
from specflow.physics.kinematics import DivergenceRms
from specflow.run_info import RunInfo
from specflow.simulation import Simulation
from specflow.snapshots import snapshots
from specflow.terms import AdvectionRotationalFormVector, Diffusion

VELOCITY = "velocity"
EXACT = "exact"
POINTS = 64
LENGTH = 2 * math.pi
VISCOSITY = 0.01
CFL_TARGET = 0.5
INITIAL_TIME_STEP = 1e-3
SNAPSHOT_INTERVAL = 1.0
REQUESTS_INTERVAL = 0.05
END = 5.0

logger = logging.getLogger("specflow.cases." + Path(__file__).stem)


def exact_spectral(mesh: Mesh, time: float) -> torch.Tensor:
    """Return the exact velocity at ``time``, spectral."""
    velocity_physical = flows.taylor_green_2d_physical(mesh, VISCOSITY, time)
    return mesh.decomposition.to_spectral(velocity_physical)


def build(output: Path) -> Case:
    """Return the case, writing to ``output``."""
    mesh = Mesh(POINTS, LENGTH, 2)
    terms = [
        Diffusion(VISCOSITY),
        AdvectionRotationalFormVector(TwoThirdsRule, velocity=VELOCITY),
    ]
    equation = Equation(VELOCITY, terms, projection=Project)
    integrator = IFRK4(INITIAL_TIME_STEP, [CFLLimiter(VELOCITY, CFL_TARGET)])
    simulation = Simulation(mesh, [equation], integrator)
    state = simulation.state
    velocity = state[VELOCITY]
    requests = {
        "divergence": DivergenceRms(velocity),
        "kinetic_energy": KineticEnergy(velocity),
        "dissipation_rate": DissipationRate(velocity, VISCOSITY),
        "kinetic_energy_rate": KineticEnergyRate(
            velocity, equation.tendency(state, state[TIME])
        ),
    }
    run_info = RunInfo(
        {
            "equation": {
                "viscosity": VISCOSITY,
                "dealiasing_radius": TwoThirdsRule.radius,
            },
            "initial_state": {"flow": "taylor_green_2d"},
            "time_stepping": {
                "integrator": "IFRK4",
                "cfl_target": CFL_TARGET,
                "initial_time_step": INITIAL_TIME_STEP,
            },
        }
    )
    outputs = Outputs(
        output,
        SNAPSHOT_INTERVAL,
        run_info,
        {"time_series": TimeSeries(requests, REQUESTS_INTERVAL)},
    )

    def initial() -> dict[str, torch.Tensor]:
        return {VELOCITY: exact_spectral(mesh, 0.0)}

    def analysis() -> None:
        error = RelativeErrorVector(velocity, Argument(EXACT))
        plan = Plan({"error": error}, mesh, name="error")
        for snapshot in snapshots(output, mesh):
            values = snapshot.values(state)
            exact = exact_spectral(mesh, snapshot.time)
            error = plan.evaluate({**values, EXACT: exact})["error"]
            snapshot.write("error", error)
            logger.info(f"relative error at t = {snapshot.time:g}: {error.item():.3e}")

    return Case(simulation, outputs, initial, END, analysis=analysis)


def main() -> None:
    """Run the case, then log the relative L2 error at each output time."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("taylor_green_2d"))
    arguments = parser.parse_args()
    configure_logging()

    case = build(arguments.output)
    case.run()
    case.analyze()


if __name__ == "__main__":
    main()
