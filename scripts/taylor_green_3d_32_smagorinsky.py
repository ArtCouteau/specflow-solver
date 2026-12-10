"""Write the 3D Taylor-Green vortex at $32^3$ and Re 1600 with Smagorinsky to a file."""

import math
import sys
import tempfile
from pathlib import Path

import h5py
import numpy as np

from specflow.equation import Equation
from specflow.graph.expressions import Expression
from specflow.graph.state import TIME
from specflow.integrators import IFRK4, CFLLimiter
from specflow.mesh import Mesh
from specflow.numerics.dealiasing import TwoThirdsProduct
from specflow.numerics.reductions import VolumeAverage
from specflow.numerics.spectral import Project, SphericalMask
from specflow.outputs import Outputs, TimeSeries
from specflow.physics import flows
from specflow.physics.energetics import (
    DissipationRate,
    Enstrophy,
    EnstrophyRate,
    Helicity,
    KineticEnergy,
    KineticEnergyRate,
)
from specflow.physics.kinematics import VelocityGradientPhysical
from specflow.physics.rheology import (
    ResidualDissipationPhysical,
    SmagorinskyStressPhysical,
)
from specflow.simulation import Simulation
from specflow.snapshots import code_commit
from specflow.terms import (
    AdvectionDivergenceFormVector,
    Diffusion,
    StressClosureSmagorinsky,
)

DATA = Path(__file__).resolve().parents[1] / "data"
DEFAULT_OUTPUT = DATA / "taylor_green_3d_32_smagorinsky.dat"
VELOCITY = "velocity"
POINTS = 32
LENGTH = 2 * math.pi
VISCOSITY = 1 / 1600
COEFFICIENT = 0.17
WIDTH = LENGTH / POINTS
CFL_TARGET = 0.5
INITIAL_TIME_STEP = 1e-3
END = 1.0
REQUESTS_INTERVAL = 0.05
TIME_SERIES = "time_series"
COLUMNS = (
    "step",
    "time",
    "energy",
    "enstrophy",
    "dissipation_rate",
    "residual_dissipation_rate",
    "kinetic_energy_rate",
    "enstrophy_rate",
    "helicity",
)


def run(directory: Path) -> np.ndarray:
    """Run the vortex with its outputs in ``directory`` and return the rows."""
    mesh = Mesh(POINTS, LENGTH, 3)
    terms = [
        Diffusion(VISCOSITY),
        AdvectionDivergenceFormVector(
            TwoThirdsProduct, variable=VELOCITY, velocity=VELOCITY
        ),
        StressClosureSmagorinsky(
            velocity=VELOCITY,
            coefficient=COEFFICIENT,
            width=WIDTH,
            filter_spectral=SphericalMask(TwoThirdsProduct.radius),
        ),
    ]
    equation = Equation(VELOCITY, terms, projection=Project)
    integrator = IFRK4(INITIAL_TIME_STEP, [CFLLimiter(VELOCITY, CFL_TARGET)])
    simulation = Simulation(mesh, [equation], integrator)
    state = simulation.state
    velocity = state[VELOCITY]
    tendency = equation.tendency(state, state[TIME])
    gradient_physical = VelocityGradientPhysical(velocity)
    stress_physical = SmagorinskyStressPhysical(gradient_physical, COEFFICIENT, WIDTH)
    residual_dissipation_physical = ResidualDissipationPhysical(
        stress_physical, gradient_physical
    )
    requests: dict[str, Expression] = {
        "energy": KineticEnergy(velocity),
        "enstrophy": Enstrophy(velocity),
        "dissipation_rate": DissipationRate(velocity, VISCOSITY),
        "residual_dissipation_rate": VolumeAverage(residual_dissipation_physical),
        "kinetic_energy_rate": KineticEnergyRate(velocity, tendency),
        "enstrophy_rate": EnstrophyRate(velocity, tendency),
        "helicity": Helicity(velocity),
    }
    time_series = {TIME_SERIES: TimeSeries(requests, REQUESTS_INTERVAL)}
    outputs = Outputs(directory, END, time_series)

    velocity_physical = flows.taylor_green_3d_physical(mesh)
    initial = {VELOCITY: mesh.decomposition.to_spectral(velocity_physical)}
    simulation.run(initial, END, outputs)

    with h5py.File(directory / f"{TIME_SERIES}.h5", "r") as series:
        columns = [np.asarray(series[name], dtype=np.float64) for name in COLUMNS]
    return np.stack(columns, axis=1)


def main(output: Path) -> None:
    """Run the vortex and write its rows to ``output``."""
    with tempfile.TemporaryDirectory() as directory:
        rows = run(Path(directory))
    header = "\n".join(
        [
            "3D Taylor-Green vortex with Smagorinsky's model, our own benchmark",
            f"points {POINTS}, length 2 pi, viscosity 1/1600, "
            f"Smagorinsky coefficient {COEFFICIENT}, width 2 pi / {POINTS}, "
            f"filter the 2/3 mask, IFRK4, CFL target {CFL_TARGET}, "
            f"initial time step {INITIAL_TIME_STEP}, end {END}, "
            f"requests interval {REQUESTS_INTERVAL}",
            f"commit {code_commit() or 'unknown'}",
            " ".join(COLUMNS),
        ]
    )
    np.savetxt(output, rows, fmt=["%d"] + 8 * ["%.17e"], header=header)


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_OUTPUT)
