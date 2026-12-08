"""The decaying 2D Taylor-Green vortex, checked against its exact solution."""

import argparse
import logging
import math
from pathlib import Path

import torch

from specflow.equation import Equation
from specflow.graph.expressions import Leaf
from specflow.graph.plan import Plan
from specflow.graph.state import State
from specflow.integrators import IFRK4, CFLTimeStep
from specflow.logs import configure_logging
from specflow.mesh import Mesh
from specflow.numerics.norms import RelativeErrorVector
from specflow.numerics.dealiasing import TwoThirdsProduct
from specflow.numerics.spectral import Project
from specflow.outputs import Outputs, TimeSeries
from specflow.physics import flows
from specflow.physics.kinematics import DivergenceRms
from specflow.simulation import Simulation
from specflow.snapshots import snapshots
from specflow.terms import AdvectionDivergenceFormVector, Diffusion

POINTS = 64
LENGTH = 2 * math.pi
VISCOSITY = 0.01
CFL_TARGET = 0.5
INITIAL_TIME_STEP = 1e-3
SNAPSHOT_INTERVAL = 1.0
REQUESTS_INTERVAL = 0.05
END = 5.0

logger = logging.getLogger("specflow.cases." + Path(__file__).stem)


def main() -> None:
    """Run the case, then log the relative L2 error at each output time."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("taylor_green_2d"))
    arguments = parser.parse_args()
    configure_logging()

    mesh = Mesh(POINTS, LENGTH, 2)
    terms = [
        Diffusion(mesh, VISCOSITY),
        AdvectionDivergenceFormVector(
            TwoThirdsProduct, variable="velocity", velocity="velocity"
        ),
    ]
    equation = Equation("velocity", terms, projection=Project)

    def exact_spectral(time: float) -> torch.Tensor:
        velocity_physical = flows.taylor_green_2d_physical(mesh, VISCOSITY, time)
        return mesh.decomposition.to_spectral(velocity_physical)

    state = State(mesh, {"velocity": exact_spectral(0.0)})
    requests = {"divergence": DivergenceRms(state["velocity"])}
    outputs = Outputs(
        arguments.output,
        SNAPSHOT_INTERVAL,
        {"time_series": TimeSeries(requests, REQUESTS_INTERVAL)},
    )
    controller = CFLTimeStep(mesh, "velocity", CFL_TARGET, INITIAL_TIME_STEP)
    simulation = Simulation(mesh, [equation], IFRK4(controller), outputs)
    simulation.run(state, END)

    loaded = State(mesh, {"velocity": torch.zeros_like(state["velocity"].tensor)})
    exact = Leaf("exact", torch.zeros_like(state["velocity"].tensor))
    error = RelativeErrorVector(loaded["velocity"], exact)
    plan = Plan({"error": error}, mesh, name="error")
    for snapshot in snapshots(arguments.output, mesh):
        snapshot.load(loaded)
        exact.tensor.copy_(exact_spectral(snapshot.time))
        error = plan.evaluate()["error"]
        snapshot.write("error", error)
        logger.info(f"relative error at t = {snapshot.time:g}: {error.item():.3e}")


if __name__ == "__main__":
    main()
