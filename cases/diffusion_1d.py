"""Multi-mode 1D diffusion, integrated exactly by IFRK4 and checked at the end.

The run writes snapshots only; the offline pass then writes the relative error
against the exact solution into each snapshot, and the time series stacks it.

Usage: ``python cases/diffusion_1d.py [--output DIRECTORY]``.
"""

import argparse
import logging
import math
from pathlib import Path

import torch

from specflow import flows
from specflow.decomposition import SerialDecomposition
from specflow.equation import Equation
from specflow.integrators import IFRK4, FixedTimeStep
from specflow.mesh import Mesh
from specflow.outputs import Outputs, snapshots
from specflow.processing import averages
from specflow.processing.time_series import time_series
from specflow.simulation import Simulation
from specflow.terms import Diffusion

POINTS = 32
LENGTH = 2 * math.pi
DIFFUSIVITY = 0.1
AMPLITUDES = {1: 1.0, 2: -0.5, 3: 0.25, 5: 0.125}
TIME_STEP = 0.05
SNAPSHOT_INTERVAL = 0.5
END = 2.0

logger = logging.getLogger(__name__)


def main() -> None:
    """Run the case, then log the relative L2 error at each output time."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("diffusion_1d"))
    arguments = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(name)s: %(message)s")

    mesh = Mesh(POINTS, LENGTH, 1, SerialDecomposition(POINTS, 1))
    equation = Equation("transport", "scalar", [Diffusion(mesh, "scalar", DIFFUSIVITY)])

    def exact_spectral(time: float) -> torch.Tensor:
        solution_physical = flows.diffusion_1d_physical(
            mesh, AMPLITUDES, DIFFUSIVITY, time
        )
        return mesh.decomposition.to_spectral(solution_physical)

    outputs = Outputs(arguments.output, SNAPSHOT_INTERVAL)
    simulation = Simulation(mesh, [equation], IFRK4(FixedTimeStep(TIME_STEP)), outputs)
    simulation.run({"scalar": exact_spectral(0.0)}, END)

    for snapshot in snapshots(arguments.output, mesh):
        exact = exact_spectral(snapshot.time)
        error = averages.relative_error(mesh, snapshot.state["scalar"], exact)
        snapshot.write("error", error)
        logger.info(f"relative error at t = {snapshot.time:g}: {error.item():.3e}")
    time_series(arguments.output, ["error"])


if __name__ == "__main__":
    main()
