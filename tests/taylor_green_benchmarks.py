"""The $32^3$ Taylor-Green benchmark runs; run as a script, it rewrites their files."""

import math
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np

from fields import make_mesh
from specflow.equation import Equation
from specflow.graph.expressions import Constant
from specflow.graph.requests import Request
from specflow.graph.state import TIME, State
from specflow.integrators import IFRK4, TimeStepLimiter
from specflow.logs import configure_logging
from specflow.mesh import Mesh
from specflow.numerics.dealiasing import TwoThirdsRule
from specflow.numerics.reductions import VolumeAverage
from specflow.numerics.spectral import Project, SphericalMask
from specflow.outputs import Diagnostics, Outputs, Restart, gather
from specflow.physics import flows
from specflow.physics.kinematics import CFLRate, StrainRateTensorPhysical
from specflow.physics.rheology import ResolvedDissipationPhysical
from specflow.processing.time_series import TIME_SERIES, read_column
from specflow.request_sets import (
    derivative_statistics,
    energetics,
    planes,
    scales,
    spectra,
    time_stepping,
)
from specflow.run_info import RunInfo
from specflow.simulation import Simulation
from specflow.snapshots import code_commit
from specflow.terms import (
    AdvectionRotationalFormVector,
    Diffusion,
    StressClosure,
    StressClosureCarreau,
    StressClosureSmagorinsky,
    Term,
)

DATA = Path(__file__).resolve().parents[1] / "data"
VELOCITY = "velocity"
POINTS = 32
LENGTH = 2 * math.pi
CFL_TARGET = 0.5
INITIAL_TIME_STEP = 1e-3
RESTART_INTERVAL = 5.0
END = 1.0
INTERVAL = 0.05
PLANES_INTERVAL = 0.1
COLUMNS = (
    "step",
    "time",
    "kinetic_energy",
    "enstrophy",
    "dissipation_rate",
    "kinetic_energy_rate",
    "enstrophy_rate",
    "helicity",
)
SMAGORINSKY_COEFFICIENT = 0.17
CARREAU_ZERO_SHEAR_VISCOSITY = 1 / 100
CARREAU_TIME_CONSTANT = 1.0
CARREAU_POWER_INDEX = 0.5


def smagorinsky(mesh: Mesh, viscosity: float) -> StressClosure:
    r"""Return Smagorinsky's closure, $\Delta = \pi / \kappa_\text{max}$, 2/3 masked."""
    return StressClosureSmagorinsky(
        velocity=VELOCITY,
        coefficient=SMAGORINSKY_COEFFICIENT,
        width=mesh.length / (TwoThirdsRule.radius * mesh.points),
        filter_spectral=SphericalMask(TwoThirdsRule.radius),
    )


def carreau(mesh: Mesh, viscosity: float) -> StressClosure:
    r"""Return Carreau's law with $\nu_\infty = \nu$, filtered by the 2/3 mask."""
    return StressClosureCarreau(
        velocity=VELOCITY,
        zero_shear_viscosity=CARREAU_ZERO_SHEAR_VISCOSITY,
        infinite_shear_viscosity=viscosity,
        time_constant=CARREAU_TIME_CONSTANT,
        power_index=CARREAU_POWER_INDEX,
        filter_spectral=SphericalMask(TwoThirdsRule.radius),
    )


@dataclass(frozen=True)
class Closure:
    """A benchmark's closure, its dissipation's dataset name and its description."""

    term: Callable[[Mesh, float], StressClosure]
    dissipation_name: str
    description: str


@dataclass(frozen=True)
class Benchmark:
    """A benchmark run: its file, its Reynolds number and its closure, if any."""

    path: Path
    reynolds: float
    closure: Closure | None = None


NEWTONIAN = Benchmark(DATA / "taylor_green_3d_32.dat", 100.0)
SMAGORINSKY = Benchmark(
    DATA / "taylor_green_3d_32_smagorinsky.dat",
    1250,
    Closure(
        smagorinsky,
        "residual_dissipation_rate",
        f"Smagorinsky coefficient {SMAGORINSKY_COEFFICIENT}, width pi / kappa_max, "
        "filter the 2/3 mask",
    ),
)
CARREAU = Benchmark(
    DATA / "taylor_green_3d_32_carreau.dat",
    1250,
    Closure(
        carreau,
        "resolved_dissipation_rate",
        f"Carreau zero-shear viscosity {CARREAU_ZERO_SHEAR_VISCOSITY}, "
        f"time constant {CARREAU_TIME_CONSTANT}, power index {CARREAU_POWER_INDEX}, "
        "filter the 2/3 mask",
    ),
)
BENCHMARKS = (NEWTONIAN, SMAGORINSKY, CARREAU)


def closure_dissipation_rate(state: State, closure: StressClosure) -> Request:
    """Return the request of the rate the closure dissipates."""
    strain_physical = StrainRateTensorPhysical(state[VELOCITY])
    stress_physical = closure.stress_physical(state[VELOCITY])
    return Request(
        VolumeAverage(ResolvedDissipationPhysical(stress_physical, strain_physical)),
        r"$\langle \sigma_{ij} S_{ij} \rangle$",
    )


def run(benchmark: Benchmark, output: Path, end: float = END) -> None:
    """Run the benchmark on $32^3$ points up to ``end``, writing to ``output``."""
    viscosity = 1 / benchmark.reynolds
    mesh = make_mesh(POINTS, 3, LENGTH)
    terms: dict[str, Term] = {
        "diffusion": Diffusion(viscosity),
        "advection": AdvectionRotationalFormVector(TwoThirdsRule, velocity=VELOCITY),
    }
    closure = benchmark.closure
    closure_term = None if closure is None else closure.term(mesh, viscosity)
    if closure_term is not None:
        terms["closure"] = closure_term
    equation = Equation(VELOCITY, list(terms.values()), projection=Project)
    arguments = State(mesh, [VELOCITY])
    integrator = IFRK4(
        INITIAL_TIME_STEP,
        [TimeStepLimiter("cfl", CFLRate(arguments[VELOCITY]), CFL_TARGET)],
    )
    simulation = Simulation(mesh, [equation], integrator)
    state = simulation.state
    velocity = state[VELOCITY]
    diffusivity = Constant(viscosity)
    if closure_term is not None:
        diffusivity = diffusivity + closure_term.viscosity_physical(velocity)
    contributions = {
        name: equation.contribution(term, state, state[TIME])
        for name, term in terms.items()
    }
    series = {
        **energetics(mesh, velocity, viscosity, equation.tendency(state, state[TIME])),
        **scales(velocity, viscosity, TwoThirdsRule.radius),
        **time_stepping(velocity, diffusivity, integrator.proposed_time_step),
        **spectra(velocity, contributions),
        **derivative_statistics(mesh, velocity),
    }
    if closure is not None and closure_term is not None:
        series[closure.dissipation_name] = closure_dissipation_rate(state, closure_term)
    velocity_planes = planes(velocity, viscosity)
    outputs = Outputs(
        output,
        RunInfo({"equation": {"reynolds_number": benchmark.reynolds}}),
        [
            Diagnostics(series, INTERVAL),
            Diagnostics(velocity_planes, PLANES_INTERVAL),
            Restart(RESTART_INTERVAL),
        ],
    )
    initial = mesh.decomposition.to_spectral(flows.taylor_green_3d_physical(mesh))
    simulation.run({VELOCITY: initial}, end, outputs)
    gather(output, f"{TIME_SERIES}.h5", series)
    gather(output, "planes.h5", velocity_planes)


def columns(benchmark: Benchmark) -> tuple[str, ...]:
    """Return the columns of a benchmark's file, with its closure's dissipation."""
    if benchmark.closure is None:
        return COLUMNS
    at = COLUMNS.index("dissipation_rate") + 1
    return (*COLUMNS[:at], benchmark.closure.dissipation_name, *COLUMNS[at:])


def write(benchmark: Benchmark, path: Path) -> None:
    """Run the benchmark and write its scalar rows to ``path``."""
    names = columns(benchmark)
    with tempfile.TemporaryDirectory() as directory:
        output = Path(directory)
        run(benchmark, output)
        with h5py.File(output / f"{TIME_SERIES}.h5", "r") as series:
            rows = np.stack(
                [
                    read_column(series, name).numpy().astype(np.float64)
                    for name in names
                ],
                axis=1,
            )
    closure = benchmark.closure
    description = "no closure" if closure is None else closure.description
    header = "\n".join(
        [
            "3D Taylor-Green vortex, our own benchmark",
            f"points {POINTS}, length 2 pi, Reynolds number {benchmark.reynolds}, "
            f"{description}, IFRK4, CFL target {CFL_TARGET}, "
            f"initial time step {INITIAL_TIME_STEP}, end {END}, "
            f"requests interval {INTERVAL}",
            f"commit {code_commit() or 'unknown'}",
            " ".join(names),
        ]
    )
    formats = ["%d"] + (len(names) - 1) * ["%.17e"]
    np.savetxt(path, rows, fmt=formats, header=header)


def main() -> None:
    """Rewrite the three benchmark files."""
    configure_logging()
    for benchmark in BENCHMARKS:
        write(benchmark, benchmark.path)


if __name__ == "__main__":
    main()
