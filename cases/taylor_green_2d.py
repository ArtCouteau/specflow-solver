"""The decaying 2D Taylor-Green vortex, checked against its exact solution.

Every snapshot holds the relative L2 error against the exact solution under
``diagnostics/error`` and the first two raw moments of the divergence under
``diagnostics/divergence_moments``; the case logs the error of the final snapshot.

Usage: ``python cases/taylor_green_2d.py [--output DIRECTORY]``.
"""

import argparse
import logging
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import override

import h5py
import torch

from specflow import flows
from specflow.catalogue import (
    Constant,
    Context,
    Diagnostic,
    DivergencePhysical,
    Field,
    Moments,
    Scalar,
    Spectral,
    Time,
    Variable,
)
from specflow.dealiasing import TwoThirdsDealiasing
from specflow.decomposition import SerialDecomposition
from specflow.equation import Equation
from specflow.integrators import IFRK4, CFLTimeStep
from specflow.mesh import Mesh
from specflow.outputs import Outputs, snapshot_paths
from specflow.processing import averages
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


def exact_spectral(mesh: Mesh, viscosity: float, time: float) -> torch.Tensor:
    """Return the exact velocity at a time, in spectral space."""
    velocity_physical = flows.taylor_green_2d_physical(mesh, viscosity, time)
    return mesh.decomposition.to_spectral(velocity_physical)


@dataclass(frozen=True)
class RelativeError(Scalar):
    """The relative L2 error of a velocity against the exact solution at its time."""

    velocity: Field[Spectral]
    viscosity: Constant
    time: Time = Time()

    @property
    @override
    def inputs(self) -> tuple[Diagnostic, ...]:
        return (self.velocity, self.viscosity, self.time)

    @override
    def compute(self, inputs: Sequence[torch.Tensor], context: Context) -> torch.Tensor:
        velocity_spectral, viscosity, time = inputs
        mesh = context.mesh
        expected_spectral = exact_spectral(mesh, viscosity.item(), time.item())
        return averages.relative_error(
            mesh, velocity_spectral, expected_spectral, component_axes=1
        )


def final_error(output: Path) -> float:
    """Return the relative error of the latest snapshot of the output directory."""
    with h5py.File(snapshot_paths(output)[-1], "r") as snapshot:
        error = snapshot["diagnostics/error"]
        if not isinstance(error, h5py.Dataset):
            raise ValueError("the latest snapshot holds no error dataset")
        return float(torch.as_tensor(error[()]).item())


def main() -> None:
    """Run the case and log the relative L2 error against the exact solution."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("taylor_green_2d"))
    arguments = parser.parse_args()
    output: Path = arguments.output
    logging.basicConfig(level=logging.INFO, format="%(name)s: %(message)s")

    mesh = Mesh(POINTS, LENGTH, 2, SerialDecomposition(POINTS, 2))
    terms = [
        Diffusion(mesh, "velocity", VISCOSITY, components=(2,)),
        DivergenceAdvection(mesh, TwoThirdsDealiasing(mesh), "velocity"),
    ]
    equation = Equation("momentum", "velocity", terms, projection=mesh.project)
    velocity = Variable("velocity")
    expressions = {
        "error": RelativeError(velocity, Constant(VISCOSITY)),
        "divergence_moments": Moments(DivergencePhysical(velocity), 2),
    }
    outputs = Outputs(output, SNAPSHOT_INTERVAL, [expressions])
    controller = CFLTimeStep(mesh, "velocity", CFL_TARGET, INITIAL_TIME_STEP)
    simulation = Simulation(mesh, [equation], IFRK4(controller), outputs)
    simulation.run({"velocity": exact_spectral(mesh, VISCOSITY, 0.0)}, END)
    logger.info(f"relative error at t = {END:g}: {final_error(output):.3e}")


if __name__ == "__main__":
    main()
