"""Multi-mode 1D diffusion, integrated exactly by IFRK4 and checked at the end.

Every snapshot holds the relative L2 error against the exact solution under
``diagnostics/error``, and the case logs that of the final snapshot.

Usage: ``python cases/diffusion_1d.py [--output DIRECTORY]``.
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
    Field,
    Scalar,
    Spectral,
    Time,
    Variable,
)
from specflow.decomposition import SerialDecomposition
from specflow.equation import Equation
from specflow.integrators import IFRK4, FixedTimeStep
from specflow.mesh import Mesh
from specflow.outputs import Outputs, snapshot_paths
from specflow.processing import averages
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


def exact_spectral(mesh: Mesh, diffusivity: float, time: float) -> torch.Tensor:
    """Return the exact solution at a time, in spectral space."""
    solution_physical = flows.diffusion_1d_physical(mesh, AMPLITUDES, diffusivity, time)
    return mesh.decomposition.to_spectral(solution_physical)


@dataclass(frozen=True)
class RelativeError(Scalar):
    """The relative L2 error of a scalar against the exact solution at its time."""

    scalar: Field[Spectral]
    diffusivity: Constant
    time: Time = Time()

    @property
    @override
    def inputs(self) -> tuple[Diagnostic, ...]:
        return (self.scalar, self.diffusivity, self.time)

    @override
    def compute(self, inputs: Sequence[torch.Tensor], context: Context) -> torch.Tensor:
        scalar_spectral, diffusivity, time = inputs
        mesh = context.mesh
        expected_spectral = exact_spectral(mesh, diffusivity.item(), time.item())
        return averages.relative_error(mesh, scalar_spectral, expected_spectral)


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
    parser.add_argument("--output", type=Path, default=Path("diffusion_1d"))
    arguments = parser.parse_args()
    output: Path = arguments.output
    logging.basicConfig(level=logging.INFO, format="%(name)s: %(message)s")

    mesh = Mesh(POINTS, LENGTH, 1, SerialDecomposition(POINTS, 1))
    equation = Equation("transport", "scalar", [Diffusion(mesh, "scalar", DIFFUSIVITY)])
    error = RelativeError(Variable("scalar"), Constant(DIFFUSIVITY))
    outputs = Outputs(output, SNAPSHOT_INTERVAL, [{"error": error}])
    simulation = Simulation(mesh, [equation], IFRK4(FixedTimeStep(TIME_STEP)), outputs)
    simulation.run({"scalar": exact_spectral(mesh, DIFFUSIVITY, 0.0)}, END)
    logger.info(f"relative error at t = {END:g}: {final_error(output):.3e}")


if __name__ == "__main__":
    main()
