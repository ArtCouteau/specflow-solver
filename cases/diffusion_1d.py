"""Multi-mode 1D diffusion, integrated exactly by IFRK4 and checked at the end."""

import argparse
import logging
import math
from pathlib import Path

import torch

from specflow.equation import Equation
from specflow.graph.expressions import Leaf
from specflow.graph.plan import Plan
from specflow.graph.state import State
from specflow.integrators import IFRK4, FixedTimeStep
from specflow.logs import configure_logging
from specflow.mesh import Mesh
from specflow.numerics.norms import RelativeErrorScalar
from specflow.outputs import Outputs
from specflow.physics import flows
from specflow.simulation import Simulation
from specflow.snapshots import snapshots
from specflow.terms import Diffusion

POINTS = 32
LENGTH = 2 * math.pi
DIFFUSIVITY = 0.1
AMPLITUDES = {1: 1.0, 2: -0.5, 3: 0.25, 5: 0.125}
TIME_STEP = 0.05
SNAPSHOT_INTERVAL = 0.5
END = 2.0

logger = logging.getLogger("specflow.cases." + Path(__file__).stem)


def main() -> None:
    """Run the case, then log the relative L2 error at each output time."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("diffusion_1d"))
    arguments = parser.parse_args()
    configure_logging()

    mesh = Mesh(POINTS, LENGTH, 1)
    equation = Equation("scalar", [Diffusion(mesh, DIFFUSIVITY)])

    def exact_spectral(time: float) -> torch.Tensor:
        solution_physical = flows.diffusion_1d_physical(
            mesh, AMPLITUDES, DIFFUSIVITY, time
        )
        return mesh.decomposition.to_spectral(solution_physical)

    outputs = Outputs(arguments.output, SNAPSHOT_INTERVAL)
    simulation = Simulation(mesh, [equation], IFRK4(FixedTimeStep(TIME_STEP)), outputs)
    state = State(mesh, {"scalar": exact_spectral(0.0)})
    simulation.run(state, END)

    loaded = State(mesh, {"scalar": torch.zeros_like(state["scalar"].tensor)})
    exact = Leaf("exact", torch.zeros_like(state["scalar"].tensor))
    plan = Plan(
        {"error": RelativeErrorScalar(loaded["scalar"], exact)}, mesh, name="error"
    )
    for snapshot in snapshots(arguments.output, mesh):
        snapshot.load(loaded)
        exact.tensor.copy_(exact_spectral(snapshot.time))
        error = plan.evaluate()["error"]
        snapshot.write("error", error)
        logger.info(f"relative error at t = {snapshot.time:g}: {error.item():.3e}")


if __name__ == "__main__":
    main()
