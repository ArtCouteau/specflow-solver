"""Write the 3D Taylor-Green vortex at $32^3$ and Re 100, our benchmark, to a file."""

import math
import sys
import tempfile
from pathlib import Path

import h5py
import numpy as np

from specflow.equation import Equation
from specflow.graph.expressions import Expression
from specflow.graph.state import State
from specflow.integrators import IFRK4, CFLTimeStep
from specflow.mesh import Mesh
from specflow.numerics.dealiasing import TwoThirdsProduct
from specflow.numerics.spectral import Project
from specflow.outputs import Outputs, TimeSeries
from specflow.physics import flows
from specflow.physics.energetics import DissipationRate, Enstrophy, KineticEnergy
from specflow.simulation import Simulation
from specflow.snapshots import code_commit
from specflow.terms import AdvectionDivergenceFormVector, Diffusion

DEFAULT_OUTPUT = Path(__file__).resolve().parents[1] / "data" / "taylor_green_3d_32.dat"
POINTS = 32
LENGTH = 2 * math.pi
VISCOSITY = 1 / 100
CFL_TARGET = 0.5
INITIAL_TIME_STEP = 1e-3
END = 1.0
REQUESTS_INTERVAL = 0.05
TIME_SERIES = "time_series"
COLUMNS = ("step", "time", "energy", "enstrophy", "dissipation_rate")


def run(directory: Path) -> np.ndarray:
    """Run the vortex with its outputs in ``directory`` and return the rows."""
    mesh = Mesh(POINTS, LENGTH, 3)
    terms = [
        Diffusion(mesh, VISCOSITY),
        AdvectionDivergenceFormVector(
            TwoThirdsProduct, variable="velocity", velocity="velocity"
        ),
    ]
    equation = Equation("velocity", terms, projection=Project)
    velocity_physical = flows.taylor_green_3d_physical(mesh)
    state = State(mesh, {"velocity": mesh.decomposition.to_spectral(velocity_physical)})
    velocity = state["velocity"]
    requests: dict[str, Expression] = {
        "energy": KineticEnergy(velocity),
        "enstrophy": Enstrophy(velocity),
        "dissipation_rate": DissipationRate(velocity, VISCOSITY),
    }
    time_series = {TIME_SERIES: TimeSeries(requests, REQUESTS_INTERVAL)}
    outputs = Outputs(directory, END, time_series)
    controller = CFLTimeStep(mesh, "velocity", CFL_TARGET, INITIAL_TIME_STEP)
    simulation = Simulation(mesh, [equation], IFRK4(controller), outputs)

    simulation.run(state, END)

    with h5py.File(directory / f"{TIME_SERIES}.h5", "r") as series:
        columns = [np.asarray(series[name], dtype=np.float64) for name in COLUMNS]
    return np.stack(columns, axis=1)


def main(output: Path) -> None:
    """Run the vortex and write its rows to ``output``."""
    with tempfile.TemporaryDirectory() as directory:
        rows = run(Path(directory))
    header = "\n".join(
        [
            "3D Taylor-Green vortex, our own benchmark",
            f"points {POINTS}, length 2 pi, viscosity 1/100, IFRK4, "
            f"CFL target {CFL_TARGET}, initial time step {INITIAL_TIME_STEP}, "
            f"end {END}, requests interval {REQUESTS_INTERVAL}",
            f"commit {code_commit() or 'unknown'}",
            " ".join(COLUMNS),
        ]
    )
    np.savetxt(output, rows, fmt=["%d"] + 4 * ["%.17e"], header=header)


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_OUTPUT)
