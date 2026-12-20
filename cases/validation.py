"""Validate the case scripts on their prescribed meshes against their references."""

import argparse
import re
import subprocess
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

import h5py
import numpy as np
import numpy.typing as npt

from specflow.logs import configure_logging, logger, table
from specflow.numerics.dealiasing import TwoThirdsRule
from specflow.numerics.spectral import band_edge
from specflow.processing.export import (
    EXPORT_NAME,
    add_to_export,
    dataset_attributes,
)
from specflow.processing.time_series import (
    LANDING_TOLERANCE,
    TIME_SERIES,
    read_column,
)
from specflow.processing.statistics import read_window_statistic
from specflow.run_info import INFO_NAME, MESH_GROUP

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data"
VALIDATION_NAME = "validation.h5"
FORCED_HIT_STATISTICS = "forced_hit_statistics.h5"
FORCED_2D_STATISTICS = "forced_2d_turbulence_statistics.h5"
LARGEST_MESHES_3D = (128, 256, 512)
LARGEST_MESHES_2D = (512, 1024, 2048, 4096, 8192)
DEFAULT_LARGEST_MESH_2D = 4096
UNDEFINED_TOLERANCE = 1e-12

TAYLOR_GREEN_REFERENCE = DATA / "TGV_Re1250.dat"
TAYLOR_GREEN_MESHES = (64, 128, 256, 512)
TAYLOR_GREEN_FALLING_UNTIL = 256
TAYLOR_GREEN_SLACK = 0.1
TAYLOR_GREEN_END = 20.0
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
A_PRIORI_MOMENTS = (
    "stress_exact_model",
    "stress_exact_exact",
    "stress_model_model",
    "dissipation_exact",
    "dissipation_model",
    "dissipation_exact_exact",
    "dissipation_exact_model",
    "dissipation_model_model",
    "strain_rate_cube",
)

HIT_REFERENCE = DATA / "comte_bellot_corrsin.dat"
HIT_MESHES = (32, 64, 128)
HIT_STATIONS = (98, 171)
HIT_TIME_UNIT = 5.08 / 1000.0
HIT_END = HIT_STATIONS[-1] * HIT_TIME_UNIT
HIT_MAX_ERROR = 0.2
HIT_MISSING = "-"
FORCED_HIT_MESHES = (64, 128, 256, 512)
FORCED_HIT_END = 33.75
FORCED_HIT_STANDARD_ERRORS = 2.0
FORCED_HIT_TOLERANCE = 0.05
FORCED_2D_MESHES = (512, 1024, 2048, 4096, 8192)
FORCED_2D_DRAG = (2.0**2 * 0.1) ** (1 / 3)
FORCED_2D_END = 25 / FORCED_2D_DRAG
A_PRIORI_NAME = re.compile(r"a_priori_stress_exact_model_(\d+)")

TAYLOR_GREEN_SOURCE = "Incompact3d, TGV_Re1250.dat"
TAYLOR_GREEN_CITATION = (
    "Dairay, Lamballais, Laizet and Vassilicos, Numerical dissipation vs. "
    "subgrid-scale modelling for large eddy simulation, Journal of Computational "
    "Physics 337 (2017) 252-274, https://doi.org/10.1016/j.jcp.2017.02.035"
)
HIT_SOURCE = (
    "AGARD-AR-345, https://torroja.dmt.upm.es/turbdata/agard/chapter3/HOM00/Hom00.dat"
)
HIT_CITATION = (
    "Comte-Bellot and Corrsin, Simple Eulerian time correlation of full- and "
    "narrow-band velocity signals in grid-generated, isotropic turbulence, "
    "Journal of Fluid Mechanics 48 (1971) 273-337, Table 3"
)
REFERENCES_GROUP = "references"
TIME_LABEL = "$t$"
WAVENUMBER_LABEL = r"$\kappa$"
REFERENCE_LABELS = {
    "energy": "$E$",
    "energy_decay_rate": r"$-\partial_t E$",
    "dissipation_rate": r"$\varepsilon$",
    "enstrophy": r"$\Omega$",
}

type Columns = dict[str, npt.NDArray[np.float64]]
type Coordinates = Sequence[tuple[str, str, npt.NDArray[np.float64]]]
type Row = tuple[str, str, str, str, str]


class Verdict(StrEnum):
    """The outcome of a check, ``recorded`` for a quantity never asserted."""

    PASS = "pass"
    FAIL = "fail"
    RECORDED = "recorded"


@dataclass(frozen=True)
class Check:
    """One error or measure of a run, with its criterion, bound and verdict."""

    name: str
    value: npt.NDArray[np.float64]
    criterion: str
    verdict: Verdict
    bound: float | None = None


@dataclass(frozen=True)
class Run:
    """One launch of a case script on $N^d$ points."""

    script: str
    points: int

    @property
    def name(self) -> str:
        """Return the name of the run's directory."""
        return f"{Path(self.script).stem}_{self.points}"


@dataclass(frozen=True)
class Reference:
    """Published data in the run's units, with its coordinates, labels and origin."""

    name: str
    source: str
    citation: str
    time: npt.NDArray[np.float64]
    quantities: Mapping[str, tuple[str, npt.NDArray[np.float64], Coordinates]]


type Checks = Callable[[Run, Mapping[Run, Path]], list[Check]]


@dataclass(frozen=True)
class Flow:
    """The case scripts of a flow, its meshes, its end and the checks of a run."""

    scripts: tuple[str, ...]
    meshes: tuple[int, ...]
    end: float
    checks: Checks
    files: tuple[str, ...] = ()
    recorded: tuple[str, ...] = ()
    references: tuple[Callable[[], Reference], ...] = ()
    dimension: int = 3

    def runs(self, largest_meshes: Mapping[int, int]) -> tuple[Run, ...]:
        """Return the runs on the meshes up to the cap of the flow's dimension."""
        largest_mesh = largest_meshes[self.dimension]
        return tuple(
            Run(script, points)
            for script in self.scripts
            for points in self.meshes
            if points <= largest_mesh
        )


def read_columns(output: Path) -> Columns:
    """Return the Incompact3d columns formed from a run's time series, by name."""
    names = (
        "time",
        "kinetic_energy",
        "kinetic_energy_rate",
        "dissipation_rate",
        "enstrophy",
        "velocity_mean_squares",
        "velocity_gradient_mean_squares",
    )
    with h5py.File(output / f"{TIME_SERIES}.h5", "r") as series:
        values = {name: read_column(series, name).numpy() for name in names}
    rows = len(values["time"])
    scalars = np.stack(
        [
            values["time"],
            values["kinetic_energy"],
            -values["kinetic_energy_rate"],
            values["dissipation_rate"],
            values["enstrophy"],
        ],
        axis=1,
    )
    columns = np.concatenate(
        [
            scalars,
            values["velocity_mean_squares"].reshape(rows, -1),
            values["velocity_gradient_mean_squares"].reshape(rows, -1),
        ],
        axis=1,
    )
    return {name: columns[:, index] for index, name in enumerate(REFERENCE_COLUMNS)}


def read_reference(reference: Path) -> Columns:
    """Return the columns of an Incompact3d reference, by name."""
    rows = np.loadtxt(reference, dtype=np.float64, comments="#", encoding="utf-8")
    return {name: rows[:, index] for index, name in enumerate(REFERENCE_COLUMNS)}


def column_errors(columns: Columns, reference: Columns, end: float) -> dict[str, float]:
    r"""Return each column's relative $L^1$ error in time over $[0, t_\text{end}]$."""
    kept = reference["time"] <= end * (1 + LANDING_TOLERANCE)
    time = reference["time"][kept]
    errors: dict[str, float] = {}
    for name in REFERENCE_COLUMNS[1:]:
        expected = reference[name][kept]
        values = np.interp(time, columns["time"], columns[name])
        difference = np.trapezoid(np.abs(values - expected), time)
        errors[name] = float(difference / np.trapezoid(np.abs(expected), time))
    return errors


def ratio(
    numerator: npt.NDArray[np.float64], denominator: npt.NDArray[np.float64]
) -> npt.NDArray[np.float64]:
    """Return the ratio, as 0 where the denominator is round-off against its largest."""
    scale = np.max(np.abs(denominator), initial=0.0)
    defined = np.abs(denominator) > UNDEFINED_TOLERANCE * scale
    return np.divide(
        numerator, denominator, out=np.zeros_like(numerator), where=defined
    )


def a_priori_measures(output: Path) -> dict[str, npt.NDArray[np.float64]]:
    r"""Return the a priori measures of Smagorinsky's closure on each coarser mesh."""
    with h5py.File(output / INFO_NAME, "r") as info:
        length = float(np.asarray(info[MESH_GROUP].attrs["length"], dtype=np.float64))
    with h5py.File(output / f"{TIME_SERIES}.h5", "r") as series:
        matches = (A_PRIORI_NAME.fullmatch(str(name)) for name in series.keys())
        meshes = sorted(int(match[1]) for match in matches if match)
        moments = {
            les_points: {
                name: read_column(series, f"a_priori_{name}_{les_points}").numpy()
                for name in A_PRIORI_MOMENTS
            }
            for les_points in meshes
        }
    return {
        f"a_priori_{name}_{les_points}": values
        for les_points, stored in moments.items()
        for name, values in measures(stored, length / les_points).items()
    }


def measures(
    moment: Mapping[str, npt.NDArray[np.float64]], width: float
) -> dict[str, npt.NDArray[np.float64]]:
    r"""Return the a priori measures from the moments at filter width $\Delta$."""
    exact, model = moment["dissipation_exact"], moment["dissipation_model"]
    exact_variance = np.maximum(moment["dissipation_exact_exact"] - exact**2, 0)
    model_variance = np.maximum(moment["dissipation_model_model"] - model**2, 0)
    covariance = moment["dissipation_exact_model"] - exact * model
    stress_squares = np.maximum(
        moment["stress_exact_exact"] * moment["stress_model_model"], 0
    )
    return {
        "stress_correlation": ratio(
            moment["stress_exact_model"], np.sqrt(stress_squares)
        ),
        "dissipation_correlation": ratio(
            covariance, np.sqrt(exact_variance * model_variance)
        ),
        "coefficient_squared": ratio(exact, width**2 * moment["strain_rate_cube"]),
    }


def convergence_check(
    name: str, error: float, points: int, coarser: tuple[int, float] | None
) -> Check:
    r"""Return the check that $e_q(N)$ falls from the coarser mesh, or levels off."""
    value = np.asarray(error, dtype=np.float64)
    if coarser is None:
        return Check(name, value, "", Verdict.RECORDED)
    coarser_points, coarser_error = coarser
    if points <= TAYLOR_GREEN_FALLING_UNTIL:
        bound = coarser_error
        passed = error < bound
        criterion = f"e < e({coarser_points})"
    else:
        bound = coarser_error * (1 + TAYLOR_GREEN_SLACK)
        passed = error <= bound
        criterion = f"e <= e({coarser_points}) (1 + {TAYLOR_GREEN_SLACK})"
    return Check(
        name, value, criterion, Verdict.PASS if passed else Verdict.FAIL, bound
    )


def taylor_green_checks(run: Run, directories: Mapping[Run, Path]) -> list[Check]:
    """Return a run's column errors against Incompact3d and its a priori measures."""
    reference = read_reference(TAYLOR_GREEN_REFERENCE)
    errors = column_errors(read_columns(directories[run]), reference, TAYLOR_GREEN_END)
    coarser: dict[str, tuple[int, float]] = {}
    meshes = [points for points in TAYLOR_GREEN_MESHES if points < run.points]
    if meshes:
        coarser_run = Run(run.script, meshes[-1])
        if coarser_run not in directories:
            raise ValueError(f"{coarser_run.name} did not finish")
        coarser_errors = column_errors(
            read_columns(directories[coarser_run]), reference, TAYLOR_GREEN_END
        )
        coarser = {
            name: (coarser_run.points, error) for name, error in coarser_errors.items()
        }
    return [
        convergence_check(f"{name}_error", error, run.points, coarser.get(name))
        for name, error in errors.items()
    ] + [
        Check(name, values, "", Verdict.RECORDED)
        for name, values in a_priori_measures(directories[run]).items()
    ]


def read_measured(path: Path) -> dict[int, Columns]:
    """Return the measured spectra of Table 3 as wavenumbers and values, by station."""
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
    measured: dict[int, Columns] = {}
    for column, station in enumerate(stations, start=1):
        kept = [row for row in table if row[column] != HIT_MISSING]
        measured[station] = {
            "wavenumbers": np.array([float(row[0]) for row in kept]),
            "values": np.array([float(row[column]) for row in kept]),
        }
    return measured


def read_spectrum(output: Path, time: float) -> Columns:
    """Return the energy spectrum a run wrote at ``time``, with its shell centres."""
    with h5py.File(output / f"{TIME_SERIES}.h5", "r") as series:
        times = read_column(series, "time").numpy()
        values = read_column(series, "energy_spectrum").numpy()
    with h5py.File(output / INFO_NAME, "r") as info:
        length = np.asarray(info[MESH_GROUP].attrs["length"], dtype=np.float64)
    rows = np.flatnonzero(np.abs(times - time) <= LANDING_TOLERANCE * abs(time))
    if len(rows) == 0:
        raise ValueError(f"the run wrote no spectrum at t = {time}")
    wavenumbers = 2 * np.pi * np.arange(values.shape[-1]) / length
    return {"wavenumbers": wavenumbers, "values": values[rows[0]]}


def station_error(
    spectrum: Columns, measured: Columns, points: int, length: float
) -> float:
    r"""Return the relative $L^1$ error in $k$ of a spectrum against the measurement."""
    width = 2 * np.pi / length
    edge = band_edge(TwoThirdsRule.radius, points, length)
    band = (measured["wavenumbers"] >= width) & (
        measured["wavenumbers"] <= edge - width / 2
    )
    kept = measured["wavenumbers"][band]
    run_wavenumbers = spectrum["wavenumbers"]
    first = np.searchsorted(run_wavenumbers, kept[0], side="right") - 1
    last = np.searchsorted(run_wavenumbers, kept[-1], side="left")
    if first < 0 or last >= len(run_wavenumbers):
        raise ValueError("the run's shells do not bracket the compared band")
    wavenumbers = run_wavenumbers[first : last + 1]
    spectral_values = spectrum["values"][first : last + 1]
    bracket = np.concatenate([wavenumbers, spectral_values])
    if not (np.all(np.isfinite(bracket)) and np.all(bracket > 0)):
        raise ValueError("the run's spectrum is not positive and finite over the band")
    values = np.exp(
        np.interp(np.log(kept), np.log(wavenumbers), np.log(spectral_values))
    )
    expected = measured["values"][band]
    difference = np.trapezoid(np.abs(values - expected), kept)
    return float(difference / np.trapezoid(np.abs(expected), kept))


def decaying_hit_checks(run: Run, directories: Mapping[Run, Path]) -> list[Check]:
    """Return a run's errors against the measured spectra at the stations."""
    measured = read_measured(HIT_REFERENCE)
    directory = directories[run]
    with h5py.File(directory / INFO_NAME, "r") as info:
        length = float(np.asarray(info[MESH_GROUP].attrs["length"], dtype=np.float64))
    checks: list[Check] = []
    for station in HIT_STATIONS:
        error = station_error(
            read_spectrum(directory, station * HIT_TIME_UNIT),
            measured[station],
            run.points,
            length,
        )
        checks.append(
            Check(
                f"energy_spectrum_error_{station}",
                np.asarray(error, dtype=np.float64),
                f"e < {HIT_MAX_ERROR}",
                Verdict.PASS if error < HIT_MAX_ERROR else Verdict.FAIL,
                HIT_MAX_ERROR,
            )
        )
    return checks


def balance_checks(statistics: Path, dissipations: Sequence[str]) -> list[Check]:
    """Return a run's balance of injection and dissipation over its window."""
    window = read_window_statistic(statistics)
    injection = window["mean/injection_rate"].item()
    dissipation = sum(window[f"mean/{name}"].item() for name in dissipations)
    errors = sum(
        window[f"standard_error/{name}"].item()
        for name in ("injection_rate", *dissipations)
    )
    bound = FORCED_HIT_STANDARD_ERRORS * errors + FORCED_HIT_TOLERANCE * dissipation
    difference = abs(injection - dissipation)
    return [
        Check(
            "injection_dissipation_imbalance",
            np.asarray(difference, dtype=np.float64),
            f"|injection - dissipation| <= {FORCED_HIT_STANDARD_ERRORS} "
            f"(se_injection + se_dissipation) + {FORCED_HIT_TOLERANCE} dissipation",
            Verdict.PASS if difference <= bound else Verdict.FAIL,
            bound,
        )
    ]


def forced_hit_checks(run: Run, directories: Mapping[Run, Path]) -> list[Check]:
    """Return a run's balance of injection and dissipation over its window."""
    return balance_checks(
        directories[run] / FORCED_HIT_STATISTICS, ("dissipation_rate",)
    )


def forced_2d_checks(run: Run, directories: Mapping[Run, Path]) -> list[Check]:
    """Return a run's balance of injection against viscous and drag dissipation."""
    return balance_checks(
        directories[run] / FORCED_2D_STATISTICS,
        ("dissipation_rate", "drag_dissipation_rate"),
    )


def reference_label(name: str) -> str:
    """Return the TeX symbol of a column of the Incompact3d reference."""
    if name in REFERENCE_LABELS:
        return REFERENCE_LABELS[name]
    stem = name.removesuffix("_mean_square")
    if stem in COMPONENTS:
        return rf"$\langle {stem}^2 \rangle$"
    component, direction = stem.removeprefix("d").split("_d")
    return rf"$\langle (\partial_{direction} {component})^2 \rangle$"


def taylor_green_reference() -> Reference:
    """Return the Incompact3d columns, already in the run's units."""
    columns = read_reference(TAYLOR_GREEN_REFERENCE)
    return Reference(
        "incompact3d_taylor_green",
        TAYLOR_GREEN_SOURCE,
        TAYLOR_GREEN_CITATION,
        columns["time"],
        {
            name: (reference_label(name), columns[name], ())
            for name in REFERENCE_COLUMNS[1:]
        },
    )


def hit_reference() -> Reference:
    """Return the measured spectra on one wavenumber axis, NaN where unmeasured."""
    measured = read_measured(HIT_REFERENCE)
    stations = sorted(measured)
    wavenumbers = np.unique(
        np.concatenate([measured[station]["wavenumbers"] for station in stations])
    )
    spectra = np.full((len(stations), len(wavenumbers)), np.nan)
    for row, station in enumerate(stations):
        columns = np.searchsorted(wavenumbers, measured[station]["wavenumbers"])
        spectra[row, columns] = measured[station]["values"]
    return Reference(
        "comte_bellot_corrsin",
        HIT_SOURCE,
        HIT_CITATION,
        np.array(stations) * HIT_TIME_UNIT,
        {
            "energy_spectrum": (
                r"$E(\kappa)$",
                spectra,
                (("wavenumber", WAVENUMBER_LABEL, wavenumbers),),
            )
        },
    )


FLOWS: dict[str, Flow] = {
    "taylor_green": Flow(
        ("taylor_green_3d.py",),
        TAYLOR_GREEN_MESHES,
        TAYLOR_GREEN_END,
        taylor_green_checks,
        references=(taylor_green_reference,),
    ),
    "decaying_hit": Flow(
        ("decaying_hit.py", "decaying_hit_smagorinsky.py"),
        HIT_MESHES,
        HIT_END,
        decaying_hit_checks,
        recorded=("decaying_hit.py",),
        references=(hit_reference,),
    ),
    "forced_hit": Flow(
        ("forced_hit.py",),
        FORCED_HIT_MESHES,
        FORCED_HIT_END,
        forced_hit_checks,
        (FORCED_HIT_STATISTICS,),
    ),
    "forced_2d_turbulence": Flow(
        ("forced_2d_turbulence.py",),
        FORCED_2D_MESHES,
        FORCED_2D_END,
        forced_2d_checks,
        (FORCED_2D_STATISTICS,),
        dimension=2,
    ),
}


def finished(directory: Path, end: float, files: Sequence[str]) -> bool:
    """Return whether a run wrote the ``files`` and a time series ending at ``end``."""
    if not all((directory / name).is_file() for name in files):
        return False
    path = directory / f"{TIME_SERIES}.h5"
    if not path.is_file():
        return False
    with h5py.File(path, "r") as series:
        time = read_column(series, "time").numpy()
    return len(time) > 0 and abs(time[-1] - end) <= LANDING_TOLERANCE * end


def launch(run: Run, directory: Path, flow: Flow) -> bool:
    """Skip a finished run, launch a missing one, and return whether it finished."""
    if finished(directory, flow.end, flow.files):
        logger.info(f"Run {run.name} is finished, skipped")
        return True
    if directory.exists():
        logger.error(
            f"Run {run.name} does not end at t = {flow.end}, "
            f"delete {directory} to launch it"
        )
        return False
    logger.info(f"Launching {run.name}")
    command = [sys.executable, str(HERE / run.script), str(run.points)]
    command += ["--output", str(directory)]
    completed = subprocess.run(command, cwd=HERE, check=False)
    return completed.returncode == 0 and finished(directory, flow.end, flow.files)


def check_label(name: str) -> str:
    """Return the TeX symbol of a check, an error $e$ of its quantity or its words."""
    words = name.removesuffix("_error").replace("_", " ")
    if name.endswith("_error"):
        return rf"$e_\text{{{words}}}$"
    return rf"$\text{{{words}}}$"


def write_quantity(
    group: h5py.Group,
    name: str,
    values: npt.NDArray[np.float64],
    label: str,
    coordinates: Coordinates = (),
) -> h5py.Dataset:
    """Write a dataset with its label and the coordinates the export attaches."""
    dataset = group.create_dataset(name, data=values)
    dataset.attrs.update(dataset_attributes(label, coordinates))
    return dataset


def write_validation(
    directory: Path,
    checks: Sequence[Check],
    references: Sequence[Reference],
    error: str | None = None,
) -> None:
    """Write each check and reference of a run, and add them to its export if any."""
    with h5py.File(directory / VALIDATION_NAME, "w", track_order=True) as file:
        if error is not None:
            file.attrs["error"] = error
        if any(check.value.ndim > 0 for check in checks):
            with h5py.File(directory / f"{TIME_SERIES}.h5", "r") as series:
                time = read_column(series, "time").numpy()
            file.create_dataset("time", data=time).attrs["label"] = TIME_LABEL
        for check in checks:
            dataset = write_quantity(
                file, check.name, check.value, check_label(check.name)
            )
            dataset.attrs["criterion"] = check.criterion
            dataset.attrs["verdict"] = str(check.verdict)
            if check.bound is not None:
                dataset.attrs["bound"] = check.bound
        for reference in references:
            group = file.require_group(REFERENCES_GROUP).create_group(
                reference.name, track_order=True
            )
            group.attrs["source"] = reference.source
            group.attrs["citation"] = reference.citation
            write_quantity(group, "time", reference.time, TIME_LABEL)
            for name, (label, values, coordinates) in reference.quantities.items():
                write_quantity(group, name, values, label, coordinates)
    if (directory / EXPORT_NAME).is_file():
        add_to_export(directory, VALIDATION_NAME)
    else:
        logger.warning(
            f"Directory {directory.name} has no {EXPORT_NAME}; validation not exported"
        )


def describe(value: npt.NDArray[np.float64]) -> str:
    """Return a number, or the range of a series, as text for the table."""
    if value.ndim == 0:
        return f"{float(value):.4e}"
    return f"{float(value.min()):.4e} to {float(value.max()):.4e}"


def check_run(flow: Flow, run: Run, finished: Mapping[Run, Path]) -> list[Row]:
    """Check a finished run, write its checks, and return its rows of the table."""
    directory = finished[run]
    recorded = run.script in flow.recorded
    references = [reference() for reference in flow.references]
    try:
        checks = flow.checks(run, finished)
    except (ArithmeticError, LookupError, OSError, ValueError) as error:
        verdict = Verdict.RECORDED if recorded else Verdict.FAIL
        write_validation(directory, [], references, str(error))
        return [(run.name, "checks", "", f"raised: {error}", verdict)]
    if recorded:
        checks = [
            Check(check.name, check.value, "", Verdict.RECORDED) for check in checks
        ]
    write_validation(directory, checks, references)
    return [
        (run.name, check.name, describe(check.value), check.criterion, check.verdict)
        for check in checks
    ]


def validate(flow: Flow, output: Path, largest_meshes: Mapping[int, int]) -> list[Row]:
    """Launch a flow's runs, check each one that finished, and return the rows."""
    runs = flow.runs(largest_meshes)
    finished = {
        run: output / run.name for run in runs if launch(run, output / run.name, flow)
    }
    rows: list[Row] = []
    for run in runs:
        if run in finished:
            rows += check_run(flow, run, finished)
        else:
            rows.append((run.name, "run", "", f"reaches t = {flow.end}", Verdict.FAIL))
    return rows


def main() -> None:
    """Validate the chosen flows, print the table and exit non-zero on a failure."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--largest-mesh-3d",
        type=int,
        choices=LARGEST_MESHES_3D,
        default=LARGEST_MESHES_3D[-1],
    )
    parser.add_argument(
        "--largest-mesh-2d",
        type=int,
        choices=LARGEST_MESHES_2D,
        default=DEFAULT_LARGEST_MESH_2D,
    )
    parser.add_argument("--output", type=Path, default=Path("validation"))
    parser.add_argument("--only", choices=sorted(FLOWS))
    arguments = parser.parse_args()
    configure_logging()
    output = arguments.output.resolve()
    largest_meshes = {3: arguments.largest_mesh_3d, 2: arguments.largest_mesh_2d}
    names = sorted(FLOWS) if arguments.only is None else [arguments.only]
    rows = [
        row for name in names for row in validate(FLOWS[name], output, largest_meshes)
    ]
    logger.info(
        table(("run", "check", "value", "criterion", "verdict"), rows, right=(2,))
    )
    if any(row[-1] == Verdict.FAIL for row in rows):
        sys.exit(1)


if __name__ == "__main__":
    main()
