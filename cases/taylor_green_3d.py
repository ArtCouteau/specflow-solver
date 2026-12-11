"""The 3D Taylor-Green vortex, compared with the Incompact3d reference at its Re."""

import argparse
import logging
import math
import tempfile
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar, override

import h5py
import numpy as np
import numpy.typing as npt
import torch

from case import COMPILE_MODES, Case, no_analysis, set_compile
from specflow.equation import Equation
from specflow.graph.expressions import Expression
from specflow.graph.state import TIME, State
from specflow.integrators import IFRK4, CFLLimiter, DiffusionLimiter, TimeStepLimiter
from specflow.logs import configure_logging
from specflow.mesh import Mesh
from specflow.numerics.dealiasing import TwoThirdsProduct
from specflow.numerics.distributions import Histogram, RawMoments
from specflow.numerics.elementwise import SquaredNormScalar
from specflow.numerics.reductions import ParsevalSum, VolumeAverage
from specflow.numerics.shells import ShellCounts, ShellWavenumbers
from specflow.numerics.spectral import (
    Gradient,
    Plane,
    Project,
    SphericalMask,
    ToPhysical,
    band_edge,
)
from specflow.outputs import Outputs, TimeSeries
from specflow.physics import flows
from specflow.physics.energetics import (
    DissipationPhysical,
    DissipationRate,
    Enstrophy,
    EnstrophyPhysical,
    EnstrophyRate,
    Helicity,
    KineticEnergy,
    KineticEnergyRate,
)
from specflow.physics.kinematics import (
    LongitudinalDerivativesPhysical,
    VelocityGradientPhysical,
    VorticitySpectral,
)
from specflow.physics.rheology import ResolvedDissipationPhysical
from specflow.physics.spectra import BudgetSpectrum, EnergySpectrum
from specflow.simulation import Simulation
from specflow.snapshots import code_commit
from specflow.terms import (
    AdvectionDivergenceFormVector,
    Diffusion,
    DiffusiveTerm,
    StressClosure,
    StressClosureCarreau,
    StressClosureSmagorinsky,
    Term,
)

DATA = Path(__file__).resolve().parents[1] / "data"
REFERENCES: dict[float, Path] = {1250: DATA / "TGV_Re1250.dat"}
VELOCITY = "velocity"
LENGTH = 2 * math.pi
REYNOLDS = 1250
CFL_TARGET = 0.5
INITIAL_TIME_STEP = 1e-3
SNAPSHOT_INTERVAL = 5.0
REQUESTS_INTERVAL = 0.02
TIME_SERIES = "time_series"
PLANES = "planes"
PLANES_INTERVAL = 0.1
END = 20.0
DERIVATIVE_BOUND = 20.0
DERIVATIVE_BINS = 200
BENCHMARK_END = 1.0
BENCHMARK_INTERVAL = 0.05
BENCHMARK_COLUMNS = (
    "step",
    "time",
    "energy",
    "enstrophy",
    "dissipation_rate",
    "kinetic_energy_rate",
    "enstrophy_rate",
    "helicity",
)

COMPONENTS = ("u", "v", "w")
DIRECTIONS = ("x", "y", "z")
REFERENCE_COLUMNS = (
    "time",
    "energy",
    "energy_decay_rate",
    "dissipation_rate",
    "enstrophy",
    *(f"{component}_mean_square" for component in COMPONENTS),
    *(
        f"d{component}_d{direction}_mean_square"
        for component in COMPONENTS
        for direction in DIRECTIONS
    ),
)
LANDING_TOLERANCE = 1e-9

logger = logging.getLogger("specflow.cases." + Path(__file__).stem)


class Closure(ABC):
    """A stress closure of the case, with the dataset name of its dissipation rate."""

    dissipation_name: ClassVar[str]

    @abstractmethod
    def term(self, mesh: Mesh, viscosity: float) -> StressClosure:
        """Return the closure's term on ``mesh`` beside the molecular viscosity."""

    @abstractmethod
    def description(self) -> str:
        """Return the closure's parameters, for the header of a benchmark."""


@dataclass(frozen=True)
class Smagorinsky(Closure):
    r"""Smagorinsky's closure at the width $\Delta = L / N$, filtered by 2/3."""

    dissipation_name: ClassVar[str] = "residual_dissipation_rate"
    coefficient: float = 0.17

    @override
    def term(self, mesh: Mesh, viscosity: float) -> StressClosure:
        return StressClosureSmagorinsky(
            velocity=VELOCITY,
            coefficient=self.coefficient,
            width=mesh.length / mesh.points,
            filter_spectral=SphericalMask(TwoThirdsProduct.radius),
        )

    @override
    def description(self) -> str:
        return (
            f"Smagorinsky coefficient {self.coefficient}, width L / N, "
            "filter the 2/3 mask"
        )


@dataclass(frozen=True)
class Carreau(Closure):
    r"""Carreau's law with the molecular viscosity as $\nu_\infty$, filtered by 2/3."""

    dissipation_name: ClassVar[str] = "resolved_dissipation_rate"
    zero_shear_viscosity: float = 1 / 100
    time_constant: float = 1.0
    power_index: float = 0.5

    @override
    def term(self, mesh: Mesh, viscosity: float) -> StressClosure:
        return StressClosureCarreau(
            velocity=VELOCITY,
            zero_shear_viscosity=self.zero_shear_viscosity,
            infinite_shear_viscosity=viscosity,
            time_constant=self.time_constant,
            power_index=self.power_index,
            filter_spectral=SphericalMask(TwoThirdsProduct.radius),
        )

    @override
    def description(self) -> str:
        return (
            f"Carreau zero-shear viscosity {self.zero_shear_viscosity}, "
            f"time constant {self.time_constant}, power index {self.power_index}, "
            "filter the 2/3 mask"
        )


CLOSURES: dict[str, Closure] = {"smagorinsky": Smagorinsky(), "carreau": Carreau()}


def build(
    points: int,
    reynolds: float,
    output: Path,
    closure: Closure | None = None,
    device: torch.device = torch.device("cpu"),
    interval: float = REQUESTS_INTERVAL,
    diffusion_target: float | None = None,
    extra_series: Callable[[State], Mapping[str, TimeSeries]] | None = None,
) -> Case:
    r"""Return the case on $N^3$ points at $Re = 1 / \nu$, writing to ``output``.

    It limits the time step by the CFL number, and by the diffusion number of
    its diffusive terms when ``diffusion_target`` is given. ``extra_series``,
    given the state, returns more time series for the outputs.
    """
    viscosity = 1 / reynolds
    mesh = Mesh(points, LENGTH, 3, device=device)
    terms: dict[str, Term] = {
        "diffusion": Diffusion(viscosity),
        "advection": AdvectionDivergenceFormVector(
            TwoThirdsProduct, variable=VELOCITY, velocity=VELOCITY
        ),
    }
    closure_term = None if closure is None else closure.term(mesh, viscosity)
    if closure_term is not None:
        terms["closure"] = closure_term
    equation = Equation(VELOCITY, list(terms.values()), projection=Project)
    limiters: list[TimeStepLimiter] = [CFLLimiter(VELOCITY, CFL_TARGET)]
    if diffusion_target is not None:
        diffusive = [term for term in terms.values() if isinstance(term, DiffusiveTerm)]
        limiters.append(DiffusionLimiter(diffusive, diffusion_target))
    integrator = IFRK4(INITIAL_TIME_STEP, limiters)
    simulation = Simulation(mesh, [equation], integrator)
    state = simulation.state
    time_series = requests(state, equation, viscosity, terms)
    if closure is not None and closure_term is not None:
        time_series[closure.dissipation_name] = closure_dissipation_rate(
            state, closure_term
        )
    outputs = Outputs(
        output,
        SNAPSHOT_INTERVAL,
        {
            TIME_SERIES: TimeSeries(time_series, interval),
            PLANES: TimeSeries(planes(state, viscosity), PLANES_INTERVAL),
            **({} if extra_series is None else extra_series(state)),
        },
    )
    velocity_physical = flows.taylor_green_3d_physical(mesh)
    initial = {VELOCITY: mesh.decomposition.to_spectral(velocity_physical)}
    reference = REFERENCES.get(reynolds)
    analysis = no_analysis if reference is None else reference_errors(output, reference)
    return Case(simulation, outputs, initial, END, reference, analysis)


def reference_errors(output: Path, reference: Path) -> Callable[[], None]:
    r"""Return the analysis writing the relative errors to ``reference``.

    It adds ``energy_error`` and ``dissipation_rate_error``, $|q - q_\text{ref}| /
    |q_\text{ref}|$ at each output time, to the time series in ``output``.
    """

    def analysis() -> None:
        expected = read_reference(reference)
        columns = read_columns(output)
        with h5py.File(output / f"{TIME_SERIES}.h5", "r+") as series:
            for name in ("energy", "dissipation_rate"):
                values = np.interp(columns["time"], expected["time"], expected[name])
                key = f"{name}_error"
                if key in series:
                    del series[key]
                series[key] = np.abs(columns[name] - values) / np.abs(values)

    return analysis


def write_benchmark(
    path: Path,
    points: int,
    reynolds: float,
    closure: Closure | None,
    device: torch.device,
) -> None:
    """Run the case up to the benchmark's end and write its scalar rows to ``path``."""
    columns: list[str] = list(BENCHMARK_COLUMNS)
    if closure is not None:
        columns.insert(columns.index("dissipation_rate") + 1, closure.dissipation_name)
    with tempfile.TemporaryDirectory() as directory:
        output = Path(directory)
        case = build(points, reynolds, output, closure, device, BENCHMARK_INTERVAL)
        case.run(BENCHMARK_END)
        with h5py.File(output / f"{TIME_SERIES}.h5", "r") as series:
            rows = np.stack(
                [np.asarray(series[name], dtype=np.float64) for name in columns],
                axis=1,
            )
    closure_text = "no closure" if closure is None else closure.description()
    header = "\n".join(
        [
            "3D Taylor-Green vortex, our own benchmark",
            f"points {points}, length 2 pi, Reynolds number {reynolds}, "
            f"{closure_text}, IFRK4, CFL target {CFL_TARGET}, "
            f"initial time step {INITIAL_TIME_STEP}, end {BENCHMARK_END}, "
            f"requests interval {BENCHMARK_INTERVAL}",
            f"commit {code_commit() or 'unknown'}",
            " ".join(columns),
        ]
    )
    formats = ["%d"] + (len(columns) - 1) * ["%.17e"]
    np.savetxt(path, rows, fmt=formats, header=header)


def closure_dissipation_rate(state: State, closure: StressClosure) -> Expression:
    r"""Return the rate $\langle \sigma_{ij} S_{ij} \rangle$ the closure dissipates."""
    gradient_physical = VelocityGradientPhysical(state[VELOCITY])
    return VolumeAverage(
        ResolvedDissipationPhysical(closure.stress_physical(state), gradient_physical)
    )


def requests(
    state: State,
    equation: Equation,
    viscosity: float,
    budget_terms: Mapping[str, Term],
) -> dict[str, Expression]:
    """Return the requests of the scalars time series, by dataset name."""
    velocity = state[VELOCITY]
    budgets = {
        name: BudgetSpectrum(velocity, equation.contribution(term, state, state[TIME]))
        for name, term in budget_terms.items()
    }
    tendency = equation.tendency(state, state[TIME])
    derivatives_physical = LongitudinalDerivativesPhysical(velocity)
    gradient = Gradient(velocity)
    return {
        "energy": KineticEnergy(velocity),
        "dissipation_rate": DissipationRate(velocity, viscosity),
        "enstrophy": Enstrophy(velocity),
        "kinetic_energy_rate": KineticEnergyRate(velocity, tendency),
        "enstrophy_rate": EnstrophyRate(velocity, tendency),
        "helicity": Helicity(velocity),
        "velocity_mean_squares": ParsevalSum(SquaredNormScalar(velocity)),
        "velocity_gradient_mean_squares": ParsevalSum(SquaredNormScalar(gradient)),
        "energy_spectrum": EnergySpectrum(velocity),
        **{f"{name}_budget_spectrum": budget for name, budget in budgets.items()},
        "longitudinal_derivative_moments": RawMoments(derivatives_physical),
        "longitudinal_derivative_counts": Histogram(
            derivatives_physical, DERIVATIVE_BOUND, DERIVATIVE_BINS
        ),
        "shell_wavenumbers": ShellWavenumbers(),
        "shell_counts": ShellCounts(),
    }


def planes(state: State, viscosity: float) -> dict[str, Expression]:
    """Return the requests of the planes time series, by dataset name."""
    velocity = state[VELOCITY]
    vorticity_physical = ToPhysical(VorticitySpectral(velocity))
    gradient_physical = VelocityGradientPhysical(velocity)
    fields: dict[str, Expression] = {
        "velocity": ToPhysical(velocity),
        "vorticity": vorticity_physical,
        "dissipation": DissipationPhysical(gradient_physical, viscosity),
        "enstrophy": EnstrophyPhysical(vorticity_physical),
    }
    return {f"{name}_plane": Plane(field) for name, field in fields.items()}


def reference_peak(reference: Path) -> tuple[float, float]:
    """Return the time and value of the reference's peak dissipation."""
    rows = [
        [float(value) for value in line.split()]
        for line in reference.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.startswith("#")
    ]
    columns = torch.tensor(rows, dtype=torch.float64).T
    return peak(columns[0], columns[3])


def peak(time: torch.Tensor, values: torch.Tensor) -> tuple[float, float]:
    """Return the time and value of the largest of a series of values."""
    index = int(values.argmax().item())
    return time[index].item(), values[index].item()


def series_peak(path: Path, name: str) -> tuple[float, float]:
    """Return the time and value of the peak of a diagnostic of a time series."""
    with h5py.File(path / f"{TIME_SERIES}.h5", "r") as series:
        time, values = (read_column(series, key) for key in ("time", name))
    return peak(time, values)


def read_column(series: h5py.File, name: str) -> torch.Tensor:
    """Return one dataset of a time series."""
    dataset = series[name]
    if not isinstance(dataset, h5py.Dataset):
        raise ValueError(f"time series entry {name!r} is not a dataset")
    return torch.from_numpy(dataset[()])


def read_reference(reference: Path) -> dict[str, npt.NDArray[np.float64]]:
    """Return the columns of an Incompact3d reference, by name."""
    rows = np.loadtxt(reference, dtype=np.float64, comments="#")
    return {name: rows[:, index] for index, name in enumerate(REFERENCE_COLUMNS)}


def read_columns(output: Path) -> dict[str, npt.NDArray[np.float64]]:
    """Return the Incompact3d columns formed from a run's time series, by name."""
    with h5py.File(output / f"{TIME_SERIES}.h5", "r") as series:
        names = (
            "time",
            "energy",
            "kinetic_energy_rate",
            "dissipation_rate",
            "enstrophy",
            "velocity_mean_squares",
            "velocity_gradient_mean_squares",
        )
        values = {name: read_column(series, name).numpy() for name in names}
    rows = len(values["time"])
    mean_squares = np.concatenate(
        [
            values["velocity_mean_squares"].reshape(rows, -1),
            values["velocity_gradient_mean_squares"].reshape(rows, -1),
        ],
        axis=1,
    )
    scalars = [
        values["time"],
        values["energy"],
        -values["kinetic_energy_rate"],
        values["dissipation_rate"],
        values["enstrophy"],
    ]
    columns = np.concatenate([np.stack(scalars, axis=1), mean_squares], axis=1)
    return {name: columns[:, index] for index, name in enumerate(REFERENCE_COLUMNS)}


def column_errors(
    columns: Mapping[str, npt.NDArray[np.float64]],
    reference: Mapping[str, npt.NDArray[np.float64]],
    end: float = END,
) -> dict[str, float]:
    r"""Return the error of each column over $[0, t_\text{end}]$.

    The error is $\int |q - q_\text{ref}| \, \mathrm{d}t / \int |q_\text{ref}| \,
    \mathrm{d}t$, with the run interpolated onto the reference's output times.
    """
    time = columns["time"]
    if time[-1] < end * (1 - LANDING_TOLERANCE):
        raise ValueError(f"the run ends at {time[-1]}, before {end}")
    kept = reference["time"] <= end * (1 + LANDING_TOLERANCE)
    reference_time = reference["time"][kept]
    errors: dict[str, float] = {}
    for name in REFERENCE_COLUMNS[1:]:
        expected = reference[name][kept]
        values = np.interp(reference_time, time, columns[name])
        difference = np.trapezoid(np.abs(values - expected), reference_time)
        errors[name] = float(
            difference / np.trapezoid(np.abs(expected), reference_time)
        )
    return errors


@dataclass(frozen=True)
class Spectrum:
    r"""An energy spectrum $E(\kappa_m)$ at one time, with its shell centres."""

    wavenumbers: npt.NDArray[np.float64]
    values: npt.NDArray[np.float64]


def read_spectrum(output: Path, time: float) -> Spectrum:
    """Return the energy spectrum a run wrote at ``time``."""
    with h5py.File(output / f"{TIME_SERIES}.h5", "r") as series:
        times, wavenumbers, values = (
            read_column(series, name).numpy()
            for name in ("time", "shell_wavenumbers", "energy_spectrum")
        )
    rows = np.flatnonzero(np.abs(times - time) <= LANDING_TOLERANCE * abs(time))
    if len(rows) == 0:
        raise ValueError(f"the run wrote no spectrum at t = {time}")
    return Spectrum(wavenumbers[rows[0]], values[rows[0]])


def spectrum_error(spectrum: Spectrum, reference: Spectrum, points: int) -> float:
    r"""Return the error of a spectrum over the resolved band of a run on $N^3$ points.

    The band holds the shells $m \ge 1$ whose every mode lies in the 2/3 band of
    $N$ points, $\kappa_m + \Delta\kappa / 2 \le \kappa_\text{max}$; the error is
    $\int |E - E_\text{ref}| \, \mathrm{d}\kappa / \int |E_\text{ref}| \,
    \mathrm{d}\kappa$ over it.
    """
    wavenumbers = spectrum.wavenumbers
    width = wavenumbers[1] - wavenumbers[0]
    edge = band_edge(TwoThirdsProduct.radius, points, LENGTH)
    band = (wavenumbers >= width / 2) & (wavenumbers + width / 2 <= edge)
    kept = wavenumbers[band]
    expected = reference.values[: len(wavenumbers)][band]
    difference = np.trapezoid(np.abs(spectrum.values[band] - expected), kept)
    return float(difference / np.trapezoid(np.abs(expected), kept))


def main() -> None:
    """Run the case, resume it or write its benchmark, and log its peak dissipation."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("points", type=int, help="the number of points N")
    parser.add_argument("--reynolds", type=float, default=REYNOLDS)
    parser.add_argument("--closure", choices=sorted(CLOSURES))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--compile", choices=COMPILE_MODES, default="off")
    parser.add_argument("--benchmark", type=Path, help="write the benchmark there")
    arguments = parser.parse_args()
    points: int = arguments.points
    reynolds: float = arguments.reynolds
    closure = None if arguments.closure is None else CLOSURES[arguments.closure]
    output: Path = arguments.output or Path(f"taylor_green_3d_{points}")
    configure_logging()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if arguments.benchmark is not None:
        write_benchmark(arguments.benchmark, points, reynolds, closure, device)
        return
    case = build(points, reynolds, output, closure, device)
    set_compile(case.simulation, arguments.compile)
    if arguments.resume:
        case.resume()
    else:
        case.run()

    peak_time, peak_dissipation = series_peak(output, "dissipation_rate")
    logger.info(f"peak dissipation {peak_dissipation:.5g} at t = {peak_time:.4g}")
    if case.reference is not None:
        reference_time, reference_dissipation = reference_peak(case.reference)
        logger.info(
            f"reference {reference_dissipation:.5g} at t = {reference_time:.4g}"
        )


if __name__ == "__main__":
    main()
