r"""Write the 3D Taylor-Green vortex at $32^3$ and Re 100, our own benchmark, to a file.

The run is resolved at $32^3$: IFRK4 with a CFL time step, $\nu = 1/100$, up to
$t = 1$. The file holds, every 0.05, the step, time, kinetic energy, enstrophy and
dissipation rate, under a header that records the settings and the commit of the code.
``tests/test_taylor_green_3d.py`` reruns this script and compares its output with
``data/taylor_green_3d_32.dat``. Regenerate that file only when a change is meant to
alter the numbers.

Usage: ``python scripts/taylor_green_3d_32.py [OUTPUT]``, ``OUTPUT`` being
``data/taylor_green_3d_32.dat`` by default.
"""

import math
import sys
import tempfile
from pathlib import Path

import h5py
import numpy as np

from specflow.equation import Equation
from specflow.graph.expressions import Expression, Input
from specflow.integrators import IFRK4, CFLTimeStep
from specflow.mesh import Mesh
from specflow.numerics.dealiasing import TwoThirdsDealiasing
from specflow.numerics.decomposition import SerialDecomposition
from specflow.numerics.operations import Project
from specflow.outputs import Outputs, TimeSeries, code_commit
from specflow.physics import flows
from specflow.physics.energetics import DissipationRate, Enstrophy, KineticEnergy
from specflow.simulation import Simulation
from specflow.terms import AdvectionDivergenceForm, Diffusion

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
    mesh = Mesh(POINTS, LENGTH, 3, SerialDecomposition(POINTS, 3))
    terms = [
        Diffusion(mesh, "velocity", VISCOSITY, components=(3,)),
        AdvectionDivergenceForm(mesh, TwoThirdsDealiasing(mesh), "velocity"),
    ]
    equation = Equation("momentum", "velocity", terms, projection=Project)
    velocity = Input("velocity")
    requests: dict[str, Expression] = {
        "energy": KineticEnergy(velocity),
        "enstrophy": Enstrophy(velocity),
        "dissipation_rate": DissipationRate(velocity, VISCOSITY),
    }
    time_series = {TIME_SERIES: TimeSeries(requests, REQUESTS_INTERVAL)}
    outputs = Outputs(directory, END, time_series)
    controller = CFLTimeStep(mesh, "velocity", CFL_TARGET, INITIAL_TIME_STEP)
    simulation = Simulation(mesh, [equation], IFRK4(controller), outputs)
    velocity_physical = flows.taylor_green_3d_physical(mesh)

    simulation.run({"velocity": mesh.decomposition.to_spectral(velocity_physical)}, END)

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
