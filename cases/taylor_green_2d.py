"""The decaying 2D Taylor-Green vortex, checked against its exact solution.

The online pass writes the rms divergence every 0.05 to the time series
``time_series.h5``. The error against the exact solution depends on more than the
state, so after the run one plan reads the exact solution as the input ``exact``
beside each snapshot's inputs, and a loop over the snapshots writes the relative error
into each and logs it.

Usage: ``python cases/taylor_green_2d.py [--output DIRECTORY]``.
"""

import argparse
import logging
import math
from pathlib import Path

import torch

from specflow.equation import Equation
from specflow.graph.expressions import Input
from specflow.graph.plan import Plan
from specflow.integrators import IFRK4, CFLTimeStep
from specflow.mesh import Mesh
from specflow.numerics.averages import RelativeError
from specflow.numerics.dealiasing import TwoThirdsDealiasing
from specflow.numerics.decomposition import SerialDecomposition
from specflow.numerics.operations import Project
from specflow.outputs import Outputs, TimeSeries, snapshots
from specflow.physics import flows
from specflow.physics.kinematics import DivergenceRms
from specflow.simulation import Simulation
from specflow.terms import AdvectionDivergenceForm, Diffusion

POINTS = 64
LENGTH = 2 * math.pi
VISCOSITY = 0.01
CFL_TARGET = 0.5
INITIAL_TIME_STEP = 1e-3
SNAPSHOT_INTERVAL = 1.0
REQUESTS_INTERVAL = 0.05
END = 5.0

logger = logging.getLogger(__name__)


def main() -> None:
    """Run the case, then log the relative L2 error at each output time."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("taylor_green_2d"))
    arguments = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(name)s: %(message)s")

    mesh = Mesh(POINTS, LENGTH, 2, SerialDecomposition(POINTS, 2))
    terms = [
        Diffusion(mesh, "velocity", VISCOSITY, components=(2,)),
        AdvectionDivergenceForm(mesh, TwoThirdsDealiasing(mesh), "velocity"),
    ]
    equation = Equation("momentum", "velocity", terms, projection=Project)

    def exact_spectral(time: float) -> torch.Tensor:
        velocity_physical = flows.taylor_green_2d_physical(mesh, VISCOSITY, time)
        return mesh.decomposition.to_spectral(velocity_physical)

    requests = {"divergence": DivergenceRms(Input("velocity"))}
    outputs = Outputs(
        arguments.output,
        SNAPSHOT_INTERVAL,
        {"time_series": TimeSeries(requests, REQUESTS_INTERVAL)},
    )
    controller = CFLTimeStep(mesh, "velocity", CFL_TARGET, INITIAL_TIME_STEP)
    simulation = Simulation(mesh, [equation], IFRK4(controller), outputs)
    simulation.run({"velocity": exact_spectral(0.0)}, END)

    error = RelativeError(Input("velocity"), Input("exact"), component_axes=1)
    plan = Plan({"error": error}, mesh, name="error")
    for snapshot in snapshots(arguments.output, mesh):
        exact = exact_spectral(snapshot.time)
        error = plan.evaluate(**snapshot.inputs, exact=exact)["error"]
        snapshot.write("error", error)
        logger.info(f"relative error at t = {snapshot.time:g}: {error.item():.3e}")


if __name__ == "__main__":
    main()
