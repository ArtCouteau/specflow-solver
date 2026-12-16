"""Multi-mode 1D diffusion, integrated exactly by IFRK4 and checked at the end."""

import argparse
import logging
import math
from pathlib import Path

import torch

from case import Case
from specflow.equation import Equation
from specflow.graph.expressions import Argument
from specflow.graph.plan import Plan
from specflow.integrators import IFRK4
from specflow.logs import configure_logging
from specflow.mesh import Mesh
from specflow.numerics.norms import RelativeErrorScalar
from specflow.outputs import Outputs
from specflow.physics import flows
from specflow.run_info import RunInfo
from specflow.simulation import Simulation
from specflow.snapshots import snapshots
from specflow.terms import Diffusion

SCALAR = "scalar"
EXACT = "exact"
POINTS = 32
LENGTH = 2 * math.pi
DIFFUSIVITY = 0.1
AMPLITUDES = {1: 1.0, 2: -0.5, 3: 0.25, 5: 0.125}
TIME_STEP = 0.05
SNAPSHOT_INTERVAL = 0.5
END = 2.0

logger = logging.getLogger("specflow.cases." + Path(__file__).stem)


def exact_spectral(mesh: Mesh, time: float) -> torch.Tensor:
    """Return the exact solution at ``time``, spectral."""
    solution_physical = flows.diffusion_1d_physical(mesh, AMPLITUDES, DIFFUSIVITY, time)
    return mesh.decomposition.to_spectral(solution_physical)


def build(output: Path) -> Case:
    """Return the case, writing to ``output``."""
    mesh = Mesh(POINTS, LENGTH, 1)
    equation = Equation(SCALAR, [Diffusion(DIFFUSIVITY)])
    run_info = RunInfo(
        {
            "equation": {"diffusivity": DIFFUSIVITY},
            "initial_state": {"flow": "diffusion_1d"},
            "time_stepping": {"integrator": "IFRK4", "time_step": TIME_STEP},
        }
    )
    outputs = Outputs(output, SNAPSHOT_INTERVAL, run_info)
    simulation = Simulation(mesh, [equation], IFRK4(TIME_STEP))

    def initial() -> dict[str, torch.Tensor]:
        return {SCALAR: exact_spectral(mesh, 0.0)}

    def analysis() -> None:
        state = simulation.state
        error = RelativeErrorScalar(state[SCALAR], Argument(EXACT))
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
    parser.add_argument("--output", type=Path, default=Path("diffusion_1d"))
    arguments = parser.parse_args()
    configure_logging()

    case = build(arguments.output)
    case.run()
    case.analyze()


if __name__ == "__main__":
    main()
