"""Decaying grid turbulence from the spectrum of Comte-Bellot and Corrsin (1971)."""

import argparse
from collections.abc import Mapping
import logging
from dataclasses import dataclass
from collections.abc import Callable
from pathlib import Path

import h5py
import numpy as np
import numpy.typing as npt
import torch

from case import Case
from closures import Closure, Smagorinsky
from spectra import TIME_SERIES, Spectrum, read_spectrum
from specflow.equation import Equation
from specflow.graph.plan import evaluate
from specflow.integrators import IFRK4, CFLLimiter, DiffusionLimiter, TimeStepLimiter
from specflow.logs import configure_logging
from specflow.mesh import Mesh
from specflow.numerics.dealiasing import TwoThirdsRule
from specflow.numerics.shells import ShellWavenumbers
from specflow.numerics.spectral import Project, band_edge
from specflow.outputs import Outputs, TimeSeries
from specflow.physics import flows
from specflow.physics.energetics import KineticEnergy
from specflow.physics.spectra import EnergySpectrum
from specflow.run_info import RunInfo
from specflow.simulation import Simulation
from specflow.terms import (
    AdvectionRotationalFormVector,
    Diffusion,
    DiffusiveTerm,
    Term,
)

DATA = Path(__file__).resolve().parents[1] / "data"
REFERENCE = DATA / "comte_bellot_corrsin.dat"
MISSING = "-"
VELOCITY = "velocity"
GRID_MESH = 5.08
SPEED = 1000.0
MESH_REYNOLDS = 34000
VISCOSITY = SPEED * GRID_MESH / MESH_REYNOLDS
LENGTH = 11 * GRID_MESH
TIME_UNIT = GRID_MESH / SPEED
INITIAL_STATION = 42
STATIONS = (98, 171)
START = INITIAL_STATION * TIME_UNIT
END = STATIONS[-1] * TIME_UNIT
LOW_WAVENUMBER_POWER = 4
VELOCITY_SEED = 0
CFL_TARGET = 0.5
DIFFUSION_TARGET = 0.5
INITIAL_TIME_STEP = 1e-3
SNAPSHOT_INTERVAL = 50 * TIME_UNIT
TIME_SERIES_INTERVAL = TIME_UNIT

CLOSURES: dict[str, Closure] = {"smagorinsky": Smagorinsky()}

logger = logging.getLogger("specflow.cases." + Path(__file__).stem)


@dataclass(frozen=True)
class MeasuredSpectrum:
    """The measured $E(k)$ at one station, in cm$^3$/s$^2$, at $k$ in cm$^{-1}$."""

    wavenumbers: npt.NDArray[np.float64]
    values: npt.NDArray[np.float64]


def read_measured(path: Path = REFERENCE) -> dict[int, MeasuredSpectrum]:
    """Return the measured spectra of Table 3, by station $t U_0 / M$."""
    rows = [
        line.split()
        for line in path.read_text(encoding="utf-8").splitlines()
        if not line.startswith("#")
    ]
    stations = next(
        [int(token) for token in row]
        for row in rows
        if row and all(token.isdigit() for token in row)
    )
    table = [row for row in rows if len(row) == len(stations) + 1]
    measured: dict[int, MeasuredSpectrum] = {}
    for column, station in enumerate(stations, start=1):
        kept = [row for row in table if row[column] != MISSING]
        measured[station] = MeasuredSpectrum(
            np.array([float(row[0]) for row in kept]),
            np.array([float(row[column]) for row in kept]),
        )
    return measured


def prescribed_spectrum(mesh: Mesh, measured: MeasuredSpectrum) -> torch.Tensor:
    r"""Return a measured $E$ on the shells $0 < \kappa_m \le \kappa_\text{max}$."""
    wavenumbers = evaluate(ShellWavenumbers(), mesh).cpu().numpy()
    edge = band_edge(TwoThirdsRule.radius, mesh.points, mesh.length)
    kept = (wavenumbers > 0) & (wavenumbers <= edge)
    shells = wavenumbers[kept]
    low, high = measured.wavenumbers[0], measured.wavenumbers[-1]
    if shells.max() > high:
        raise ValueError(f"shells up to {shells.max()} lie beyond the data at {high}")
    logarithms = np.interp(
        np.log(shells), np.log(measured.wavenumbers), np.log(measured.values)
    )
    below = measured.values[0] * (shells / low) ** LOW_WAVENUMBER_POWER
    spectrum = np.zeros_like(wavenumbers)
    spectrum[kept] = np.where(shells < low, below, np.exp(logarithms))
    return torch.from_numpy(spectrum)


def initial_velocity_spectral(mesh: Mesh) -> torch.Tensor:
    """Return the seeded random velocity holding the spectrum of the first station."""
    spectrum = prescribed_spectrum(mesh, read_measured()[INITIAL_STATION])
    generator = torch.Generator().manual_seed(VELOCITY_SEED)
    return flows.random_velocity_spectral(mesh, spectrum, generator)


def station_error(spectrum: Spectrum, measured: MeasuredSpectrum, points: int) -> float:
    r"""Return the error of a run's $E$ against the measured one over its band."""
    width = 2 * np.pi / LENGTH
    edge = band_edge(TwoThirdsRule.radius, points, LENGTH)
    band = (measured.wavenumbers >= width) & (measured.wavenumbers <= edge - width / 2)
    kept = measured.wavenumbers[band]
    first = np.searchsorted(spectrum.wavenumbers, kept[0], side="right") - 1
    last = np.searchsorted(spectrum.wavenumbers, kept[-1], side="left")
    if first < 0 or last >= len(spectrum.wavenumbers):
        raise ValueError("the run's shells do not bracket the compared band")
    wavenumbers = spectrum.wavenumbers[first : last + 1]
    spectral_values = spectrum.values[first : last + 1]
    bracket = np.concatenate([wavenumbers, spectral_values])
    if not (np.all(np.isfinite(bracket)) and np.all(bracket > 0)):
        raise ValueError("the run's spectrum is not positive and finite over the band")
    values = np.exp(
        np.interp(np.log(kept), np.log(wavenumbers), np.log(spectral_values))
    )
    expected = measured.values[band]
    difference = np.trapezoid(np.abs(values - expected), kept)
    return float(difference / np.trapezoid(np.abs(expected), kept))


def station_errors(output: Path, points: int) -> Callable[[], None]:
    """Return the analysis writing the errors against the measured stations."""

    def analysis() -> None:
        measured = read_measured()
        errors = [
            station_error(
                read_spectrum(output, station * TIME_UNIT), measured[station], points
            )
            for station in STATIONS
        ]
        with h5py.File(output / f"{TIME_SERIES}.h5", "r+") as series:
            attributes = series["energy_spectrum"].attrs
            attributes["station_times"] = [station * TIME_UNIT for station in STATIONS]
            attributes["station_errors"] = errors

    return analysis


def build(
    points: int,
    output: Path,
    closure: Closure | None = None,
    device: torch.device = torch.device("cpu"),
) -> Case:
    """Return the case on $N^3$ points in cm and s, writing to ``output``."""
    mesh = Mesh(points, LENGTH, 3, device=device)
    terms: dict[str, Term] = {
        "diffusion": Diffusion(VISCOSITY),
        "advection": AdvectionRotationalFormVector(TwoThirdsRule, velocity=VELOCITY),
    }
    limiters: list[TimeStepLimiter] = [CFLLimiter(VELOCITY, CFL_TARGET)]
    if closure is not None:
        terms["closure"] = closure.term(mesh, VISCOSITY, VELOCITY)
        diffusive = [term for term in terms.values() if isinstance(term, DiffusiveTerm)]
        limiters.append(DiffusionLimiter(diffusive, DIFFUSION_TARGET))
    equation = Equation(VELOCITY, list(terms.values()), projection=Project)
    simulation = Simulation(mesh, [equation], IFRK4(INITIAL_TIME_STEP, limiters))
    velocity = simulation.state[VELOCITY]
    requests = {
        "kinetic_energy": KineticEnergy(velocity),
        "energy_spectrum": EnergySpectrum(velocity),
        "shell_wavenumbers": ShellWavenumbers(),
    }
    parameters: dict[str, Mapping[str, float | int | str]] = {
        "equation": {
            "viscosity": VISCOSITY,
            "grid_mesh": GRID_MESH,
            "mesh_reynolds_number": MESH_REYNOLDS,
            "speed": SPEED,
            "dealiasing_radius": TwoThirdsRule.radius,
        },
        "initial_state": {
            "initial_station": INITIAL_STATION,
            "low_wavenumber_power": LOW_WAVENUMBER_POWER,
            "velocity_seed": VELOCITY_SEED,
        },
        "time_stepping": {
            "integrator": "IFRK4",
            "cfl_target": CFL_TARGET,
            "initial_time_step": INITIAL_TIME_STEP,
            **({} if closure is None else {"diffusion_target": DIFFUSION_TARGET}),
        },
    }
    if closure is not None:
        parameters["closure"] = closure.parameters()
    outputs = Outputs(
        output,
        SNAPSHOT_INTERVAL,
        RunInfo(parameters),
        {TIME_SERIES: TimeSeries(requests, TIME_SERIES_INTERVAL)},
    )

    def initial() -> dict[str, torch.Tensor]:
        return {VELOCITY: initial_velocity_spectral(mesh)}

    return Case(
        simulation,
        outputs,
        initial,
        END,
        REFERENCE,
        station_errors(output, points),
        START,
    )


def main() -> None:
    """Run or resume the case."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("points", type=int, help="the number of points N")
    parser.add_argument("--closure", choices=sorted(CLOSURES))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--resume", action="store_true")
    arguments = parser.parse_args()
    points: int = arguments.points
    closure = None if arguments.closure is None else CLOSURES[arguments.closure]
    output: Path = arguments.output or Path(f"decaying_hit_{points}")
    configure_logging()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    case = build(points, output, closure, device)
    if arguments.resume:
        case.resume()
    else:
        case.run()
    case.analyze()
    logger.info(f"ran to t = {END:.6g} s, outputs in {output}")


if __name__ == "__main__":
    main()
