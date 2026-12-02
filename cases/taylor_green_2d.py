"""The decaying 2D Taylor-Green vortex, checked against its exact solution.

The run writes snapshots only; the offline pass then writes the relative error
against the exact solution and the rms divergence into each snapshot, and the time
series stacks them.

Usage: ``python cases/taylor_green_2d.py [--output DIRECTORY]``.
"""

import argparse
import logging
import math
from pathlib import Path

import torch

from specflow import flows
from specflow.dealiasing import TwoThirdsDealiasing
from specflow.decomposition import SerialDecomposition
from specflow.equation import Equation
from specflow.integrators import IFRK4, CFLTimeStep
from specflow.mesh import Mesh
from specflow.outputs import Outputs, snapshots
from specflow.processing import averages, diagnostics
from specflow.processing.time_series import time_series
from specflow.simulation import Simulation
from specflow.terms import Diffusion, DivergenceAdvection

POINTS = 64
LENGTH = 2 * math.pi
VISCOSITY = 0.01
CFL_TARGET = 0.5
INITIAL_TIME_STEP = 1e-3
SNAPSHOT_INTERVAL = 1.0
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
        DivergenceAdvection(mesh, TwoThirdsDealiasing(mesh), "velocity"),
    ]
    equation = Equation("momentum", "velocity", terms, projection=mesh.project)

    def exact_spectral(time: float) -> torch.Tensor:
        velocity_physical = flows.taylor_green_2d_physical(mesh, VISCOSITY, time)
        return mesh.decomposition.to_spectral(velocity_physical)

    outputs = Outputs(arguments.output, SNAPSHOT_INTERVAL)
    controller = CFLTimeStep(mesh, "velocity", CFL_TARGET, INITIAL_TIME_STEP)
    simulation = Simulation(mesh, [equation], IFRK4(controller), outputs)
    simulation.run({"velocity": exact_spectral(0.0)}, END)

    for snapshot in snapshots(arguments.output, mesh):
        velocity_spectral = snapshot.state["velocity"]
        exact = exact_spectral(snapshot.time)
        error = averages.relative_error(
            mesh, velocity_spectral, exact, component_axes=1
        )
        snapshot.write("error", error)
        snapshot.write(
            "divergence", diagnostics.divergence_rms(mesh, velocity_spectral)
        )
        logger.info(f"relative error at t = {snapshot.time:g}: {error.item():.3e}")
    time_series(arguments.output, ["error", "divergence"])


if __name__ == "__main__":
    main()
