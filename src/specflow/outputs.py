"""The outputs of a simulation in one directory: snapshots and time series.

Snapshots are named by a zero-padded index, ``snapshot_000000.h5``, and hold the
spectral state, each variable under ``state/<equation>/<variable>`` with the name of the
equation evolving it, and the metadata as attributes: ``time``, ``step``, ``time_step``
(the time step proposed from the snapshot's state), ``points``, ``length``,
``dimension``, ``dtype`` and ``commit`` (empty unless the package is the
``src/specflow`` of a git checkout). A snapshot also holds what each stochastic process
saved under ``stochastic_processes/<name>/<key>``, and the run writes nothing else into
it; the offline pass, a loop over the snapshots that ``snapshots`` yields, adds
diagnostics under ``diagnostics/<name>``.

A run is the only writer of its time series, each in its own file ``<name>.h5``: one
resizable dataset each for ``time``, ``step``, ``commit`` (that of the code which
evaluated the row, as in a snapshot) and every request of that time series, with one
row per output time of its interval, a result of any shape getting the rows on a
leading axis, and the interval as the attribute ``interval``. The time series due at
an output time are evaluated in one pass, and their results are buffered on the CPU and
appended at each snapshot, before it is written, so that a run failing in between
leaves rows past the latest snapshot; a resumed run cuts every time series back to the
latest snapshot's step and continues it. Fields go through the decomposition's gather
and scatter, while stochastic processes, replicated on every rank, are written as they
are and loaded whole. Only rank 0 writes, and nothing is ever deleted or overwritten
but the rows a resume cuts back.
"""

import math
import re
import subprocess
from collections.abc import Collection, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import numpy.typing as npt
import torch

from specflow.equation import Equation
from specflow.graph.expressions import Expression
from specflow.graph.inputs import State
from specflow.graph.plan import Plan
from specflow.mesh import Mesh

type SavedProcesses = Mapping[str, Mapping[str, torch.Tensor]]

SNAPSHOT_PREFIX = "snapshot_"
SNAPSHOT_NAME = re.compile(rf"{SNAPSHOT_PREFIX}([0-9]+)\.h5")
RESERVED_NAMES = ("time", "step", "commit")
TIME_STATISTICS_NAME = "time_statistics.h5"


@dataclass(frozen=True)
class Snapshot:
    """A state loaded from a snapshot, with its time, step and proposed time step.

    ``equations`` maps each variable to the name of the equation it was stored
    under, and ``stochastic_processes`` holds what each stochastic process saved, by
    name, on the CPU.
    """

    state: dict[str, torch.Tensor]
    time: float
    step: int
    time_step: float
    equations: dict[str, str]
    stochastic_processes: dict[str, dict[str, torch.Tensor]]


@dataclass(frozen=True)
class TimeSeries:
    """The requests of one time series, by dataset name, and its interval in time.

    A time series holds at least one request, an expression of the inputs the run
    binds. Each result must be complete on rank 0, which writes its own with no
    gather: a scalar replicated on every rank, or a plane gathered onto rank 0.
    """

    requests: Mapping[str, Expression]
    interval: float


class Outputs:
    """The output directory of a simulation, its snapshot interval and time series.

    Args:
        path: The output directory, created if missing.
        snapshot_interval: The time between the output times of the snapshots.
        time_series: The time series of the online pass, by file name, each written
            to ``<name>.h5``. No file or request name is ``time``, ``step`` or
            ``commit`` or holds a ``/``, no file is named like a snapshot or the
            time-statistics file, and a request name appears in at most one time
            series.

    Raises:
        ValueError: An interval is not positive and finite, a time series holds no
            request, or a name is invalid.
    """

    def __init__(
        self,
        path: Path | str,
        snapshot_interval: float,
        time_series: Mapping[str, TimeSeries] | None = None,
    ) -> None:
        self.path = Path(path)
        self.snapshot_interval = snapshot_interval
        self.time_series = dict(time_series or {})
        _check_interval("snapshot", snapshot_interval)
        seen: set[str] = set()
        for name, series in self.time_series.items():
            _check_name("time series", name)
            file_name = f"{name}.h5"
            if file_name == TIME_STATISTICS_NAME or SNAPSHOT_NAME.fullmatch(file_name):
                raise ValueError(
                    f"time series name {name!r} clashes with another output file"
                )
            _check_interval(f"time series {name!r}", series.interval)
            if not series.requests:
                raise ValueError(f"time series {name!r} holds no request")
            for request in series.requests:
                _check_name("request", request)
                if request in seen:
                    raise ValueError(
                        f"request name {request!r} appears in several time series"
                    )
                seen.add(request)

    def latest_snapshot(self, mesh: Mesh) -> Snapshot:
        """Return the latest snapshot of the directory, loaded onto the mesh."""
        return load_snapshot(_latest_snapshot_path(self.path), mesh)

    def open(
        self,
        mesh: Mesh,
        equations: Sequence[Equation],
        inputs: Mapping[str, torch.Tensor],
        due: Iterable[Collection[str]],
        resumed: bool = False,
    ) -> "OutputWriter":
        """Return the writer of a run, checking the directory and every request.

        ``inputs`` are those the run binds at its start, by name; ``due`` holds each
        set of time series, by name, due together at an output time of the run, and
        one plan is built for each, over the union of their requests, on the mesh.
        ``equations`` are those of the run. A fresh run refuses a directory that holds
        snapshots or any of the time series; a resumed run continues the numbering
        after the latest snapshot, and each time series from the latest snapshot's
        step once its interval matches the stored one and its requests, evaluated on
        ``inputs``, match the shapes of its rows.

        Raises:
            FileExistsError: A fresh run's directory holds snapshots or one of the
                time series.
            ValueError: A request reads an input the run does not bind, or a resumed
                run's time series has another interval or holds other requests or
                rows of other shapes; nothing is written.
        """
        return OutputWriter(self, mesh, equations, inputs, due, resumed)


class OutputWriter:
    """The outputs of one run: snapshot numbering and buffered request results.

    ``inputs`` are those the run binds at its start, ``due`` holds each set of time
    series due together at an output time, and ``resumed`` is whether the run
    continues from the latest snapshot, already written at its start time.
    """

    def __init__(
        self,
        outputs: Outputs,
        mesh: Mesh,
        equations: Sequence[Equation],
        inputs: Mapping[str, torch.Tensor],
        due: Iterable[Collection[str]],
        resumed: bool,
    ) -> None:
        self._outputs = outputs
        self._mesh = mesh
        self._equation_names = {e.variable: e.name for e in equations}
        self._writes = mesh.decomposition.rank == 0
        self._commit = code_commit()
        self._series = {
            name: _SeriesWriter(outputs.path / f"{name}.h5", series)
            for name, series in outputs.time_series.items()
        }
        sets = {frozenset(names) for names in due if names}
        if resumed:
            sets.add(frozenset(self._series))
        self._plans = {
            names: Plan(
                {
                    request: value
                    for name in sorted(names)
                    for request, value in outputs.time_series[name].requests.items()
                },
                mesh,
                name=f"time series {', '.join(sorted(names))}",
            )
            for names in sets
        }
        for names, plan in self._plans.items():
            missing = sorted(plan.input_names - inputs.keys())
            if missing:
                raise ValueError(
                    f"the time series {', '.join(sorted(names))} read inputs the run "
                    f"does not bind: {', '.join(missing)}"
                )
        self.resumed = resumed
        path = outputs.path
        indices = _snapshot_indices(path)
        if resumed:
            self._index = indices[-1] + 1
            with h5py.File(_latest_snapshot_path(path), "r") as snapshot:
                latest_step = int(_number(snapshot.attrs, "step"))
            plan = self._plans[frozenset(self._series)]
            results = plan.evaluate(**inputs)
            for series in self._series.values():
                series.check(results)
            if self._writes:
                for series in self._series.values():
                    series.cut_back(latest_step)
            return
        self._index = 0
        if indices:
            raise FileExistsError(
                f"{path} already holds snapshots; resume or choose another directory"
            )
        for series in self._series.values():
            if series.path.exists():
                raise FileExistsError(
                    f"{path} already holds the time series {series.path.name}; "
                    f"resume or choose another directory"
                )

    def sample(
        self,
        names: Collection[str],
        inputs: Mapping[str, torch.Tensor],
        time: float,
        step: int,
    ) -> None:
        """Buffer the results of chosen time series, at an output time of theirs.

        ``names`` are those of the time series, one of the sets given as due, and
        ``inputs`` are those the run binds, holding the live state, which the
        requests read but never keep.
        """
        if not names:
            return
        results = self._plans[frozenset(names)].evaluate(**inputs)
        for name in names:
            self._series[name].sample(results, time, step)

    def write(
        self,
        state: State,
        stochastic_processes: SavedProcesses,
        time: float,
        step: int,
        time_step: float,
    ) -> None:
        """Append the buffered results, then write the snapshot of an output time.

        ``stochastic_processes`` holds what each stochastic process saved, by name.

        Raises:
            FloatingPointError: A buffered result is not finite; nothing is written.
        """
        columns = [(series, series.columns()) for series in self._series.values()]
        mesh = self._mesh
        gathered = {key: mesh.decomposition.gather(t) for key, t in state.items()}
        if self._writes:
            self._outputs.path.mkdir(parents=True, exist_ok=True)
            for series, series_columns in columns:
                series.append(series_columns, self._commit)
            path = _snapshot_path(self._outputs.path, self._index)
            with h5py.File(path, "w-") as snapshot:
                snapshot.attrs.update(
                    {
                        "time": time,
                        "step": step,
                        "time_step": time_step,
                        "points": mesh.points,
                        "length": mesh.length,
                        "dimension": mesh.dimension,
                        "dtype": _dtype_name(mesh),
                        "commit": self._commit,
                    }
                )
                for key, tensor in gathered.items():
                    snapshot.create_dataset(
                        f"state/{self._equation_names[key]}/{key}",
                        data=tensor.cpu().numpy(),
                    )
                for name, saved in stochastic_processes.items():
                    for key, tensor in saved.items():
                        snapshot.create_dataset(
                            f"stochastic_processes/{name}/{key}",
                            data=tensor.cpu().numpy(),
                        )
        self._index += 1
        for series in self._series.values():
            series.clear()


class _SeriesWriter:
    """The file of one time series, its interval and its rows buffered on the CPU.

    Every rank opens the file to check it on resume, and rank 0 then reopens it to
    cut it back, with nothing ordering the opens: on several ranks, HDF5's file
    locking may refuse the reopen, a limit left while only the serial decomposition
    exists.
    """

    def __init__(self, path: Path, series: TimeSeries) -> None:
        self.path = path
        self._interval = series.interval
        self._times: list[float] = []
        self._steps: list[int] = []
        self._buffers: dict[str, list[torch.Tensor]] = {
            name: [] for name in series.requests
        }

    def sample(
        self, results: Mapping[str, torch.Tensor], time: float, step: int
    ) -> None:
        self._times.append(time)
        self._steps.append(step)
        for name, buffer in self._buffers.items():
            buffer.append(results[name].to("cpu", copy=True))

    def check(self, results: Mapping[str, torch.Tensor]) -> None:
        shapes: dict[str, tuple[int, ...]] = {}
        if self.path.exists():
            with h5py.File(self.path, "r") as series:
                interval = _number(series.attrs, "interval")
                if interval != self._interval:
                    raise ValueError(
                        f"the time series {self.path.name} has the interval "
                        f"{interval}, expected {self._interval}"
                    )
                shapes = {
                    name: tuple(_dataset(series, name).shape[1:])
                    for name in map(str, series)
                    if name not in RESERVED_NAMES
                }
        if shapes.keys() != self._buffers.keys():
            raise ValueError(
                f"the time series {self.path.name} holds the requests "
                f"{sorted(shapes)}, expected {sorted(self._buffers)}"
            )
        for name in self._buffers:
            result = results[name]
            if tuple(result.shape) != shapes[name]:
                raise ValueError(
                    f"the time series {self.path.name} holds the request {name!r} "
                    f"in rows of shape {shapes[name]}, expected {tuple(result.shape)}"
                )

    def cut_back(self, latest_step: int) -> None:
        with h5py.File(self.path, "r+") as series:
            rows = int((_read(series, "step") <= latest_step).sum())
            for name in series:
                _dataset(series, str(name)).resize(rows, axis=0)

    def columns(self) -> dict[str, torch.Tensor]:
        if not self._steps:
            return {}
        columns = {name: torch.stack(buffer) for name, buffer in self._buffers.items()}
        for row, step in enumerate(self._steps):
            for name, column in columns.items():
                if not torch.isfinite(column[row]).all():
                    raise FloatingPointError(
                        f"request {name!r} is not finite at step {step}, "
                        f"time {self._times[row]:.6g}"
                    )
        return columns

    def append(self, columns: Mapping[str, torch.Tensor], commit: str) -> None:
        if not self._steps:
            return
        commits = len(self._steps) * [commit]
        with h5py.File(self.path, "a") as series:
            series.attrs["interval"] = self._interval
            _append(series, "time", np.array(self._times, dtype=np.float64))
            _append(series, "step", np.array(self._steps, dtype=np.int64))
            _append(series, "commit", np.array(commits, dtype=h5py.string_dtype()))
            for name, column in columns.items():
                _append(series, name, column.numpy())

    def clear(self) -> None:
        self._times.clear()
        self._steps.clear()
        for buffer in self._buffers.values():
            buffer.clear()


def _check_interval(kind: str, interval: float) -> None:
    if not (math.isfinite(interval) and interval > 0):
        raise ValueError(f"{kind} interval must be positive and finite, got {interval}")


def _check_name(kind: str, name: str) -> None:
    if name in RESERVED_NAMES:
        raise ValueError(f"{kind} name {name!r} is reserved")
    if "/" in name:
        raise ValueError(f"{kind} name {name!r} holds a '/'")


def load_snapshot(path: Path, mesh: Mesh) -> Snapshot:
    """Return a snapshot, its state by variable, scattered onto the mesh's device.

    The stochastic processes, replicated on every rank, are loaded whole on the CPU.

    Raises:
        ValueError: The snapshot was written on a mesh of other points, length,
            dimension or dtype.
    """
    with h5py.File(path, "r") as snapshot:
        attrs = snapshot.attrs
        expected: dict[str, float | str] = {
            "points": mesh.points,
            "length": mesh.length,
            "dimension": mesh.dimension,
        }
        stored: dict[str, float | str] = {
            name: _number(attrs, name) for name in expected
        }
        expected["dtype"] = _dtype_name(mesh)
        stored["dtype"] = str(attrs["dtype"])
        for name, value in expected.items():
            if stored[name] != value:
                raise ValueError(
                    f"snapshot {path} has {name} {stored[name]}, expected {value}"
                )
        state: dict[str, torch.Tensor] = {}
        equations: dict[str, str] = {}
        for equation, group in _groups(snapshot, "state", path).items():
            for key in group:
                state[str(key)] = _load_field(group, str(key), mesh)
                equations[str(key)] = equation
        stochastic_processes: dict[str, dict[str, torch.Tensor]] = {}
        if "stochastic_processes" in snapshot:
            groups = _groups(snapshot, "stochastic_processes", path)
            stochastic_processes = {
                name: _load_saved(group, f"stochastic_processes/{name}", path)
                for name, group in groups.items()
            }
        return Snapshot(
            state,
            _number(attrs, "time"),
            int(_number(attrs, "step")),
            _number(attrs, "time_step"),
            equations,
            stochastic_processes,
        )


class OfflineSnapshot:
    """A snapshot loaded by the offline pass, to which diagnostics are written.

    ``state``, ``stochastic_processes``, ``time``, ``step`` and ``time_step``, the time
    step proposed from the state, are those of the loaded snapshot, and ``path`` is its
    file. ``inputs`` binds the names a run binds, for a plan: each variable, ``time``
    and ``time_step`` as 0-D tensors on the mesh's device and in its dtype, and the
    values of each stochastic process.
    """

    def __init__(
        self, path: Path, snapshot: Snapshot, mesh: Mesh, commit: str, writes: bool
    ) -> None:
        self.path = path
        self.state = snapshot.state
        self.stochastic_processes = snapshot.stochastic_processes
        self.time = snapshot.time
        self.step = snapshot.step
        self.time_step = snapshot.time_step
        scalars = {"time": snapshot.time, "time_step": snapshot.time_step}
        self.inputs: dict[str, torch.Tensor] = {
            **snapshot.state,
            **{
                name: torch.tensor(value, dtype=mesh.dtype, device=mesh.device)
                for name, value in scalars.items()
            },
            **{
                name: saved["values"]
                for name, saved in snapshot.stochastic_processes.items()
            },
        }
        self._commit = commit
        self._writes = writes
        self._held = _diagnostic_names(path)

    def write(self, name: str, tensor: torch.Tensor) -> None:
        """Add a diagnostic under ``diagnostics/<name>``, with the code's ``commit``.

        Every rank checks the name; rank 0 writes the tensor as it is.

        Raises:
            ValueError: The name is reserved, holds a ``/`` or is already held by the
                snapshot; nothing is written.
        """
        if name in RESERVED_NAMES:
            raise ValueError(f"diagnostic name {name!r} is reserved")
        if "/" in name:
            raise ValueError(f"diagnostic name {name!r} holds a '/'")
        if name in self._held:
            raise ValueError(f"{self.path} already holds the diagnostic {name!r}")
        self._held.add(name)
        if not self._writes:
            return
        with h5py.File(self.path, "r+") as snapshot:
            dataset = snapshot.create_dataset(
                f"diagnostics/{name}", data=tensor.cpu().numpy()
            )
            dataset.attrs["commit"] = self._commit


def snapshots(
    directory: Path | str, mesh: Mesh, indices: Iterable[int] | None = None
) -> Iterator[OfflineSnapshot]:
    """Yield the snapshots of a run in index order, each loaded onto the mesh.

    The offline pass loads one snapshot at a time, the next one only when the loop
    asks for it; every rank loads it. Nothing in a snapshot changes but what ``write``
    adds.

    Args:
        directory: The output directory of a run.
        mesh: The mesh the snapshots were written on.
        indices: The indices of the snapshots to load, all of them by default.

    Raises:
        FileNotFoundError: A chosen snapshot does not exist, raised before any is
            yielded.
    """
    directory = Path(directory)
    chosen = _snapshot_indices(directory) if indices is None else sorted(set(indices))
    paths = [_snapshot_path(directory, index) for index in chosen]
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f"{path} does not exist")
    writes = mesh.decomposition.rank == 0
    commit = code_commit()
    for path in paths:
        yield OfflineSnapshot(path, load_snapshot(path, mesh), mesh, commit, writes)


def _diagnostic_names(path: Path) -> set[str]:
    with h5py.File(path, "r") as snapshot:
        group = snapshot.get("diagnostics")
        return {str(name) for name in group} if isinstance(group, h5py.Group) else set()


def _groups(group: h5py.Group, name: str, path: Path) -> dict[str, h5py.Group]:
    parent = group.get(name)
    if not isinstance(parent, h5py.Group):
        raise ValueError(f"snapshot {path} holds no {name} group")
    groups: dict[str, h5py.Group] = {}
    for key in parent:
        child = parent[key]
        if not isinstance(child, h5py.Group):
            raise ValueError(f"snapshot {path} entry {name}/{key} is not a group")
        groups[str(key)] = child
    return groups


def _load_saved(group: h5py.Group, name: str, path: Path) -> dict[str, torch.Tensor]:
    saved: dict[str, torch.Tensor] = {}
    for key in group:
        dataset = group[key]
        if not isinstance(dataset, h5py.Dataset):
            raise ValueError(f"snapshot {path} entry {name}/{key} is not a dataset")
        saved[str(key)] = torch.as_tensor(dataset[()])
    return saved


def _load_field(group: h5py.Group, key: str, mesh: Mesh) -> torch.Tensor:
    dataset = group[key]
    if not isinstance(dataset, h5py.Dataset):
        raise ValueError(f"state key {key!r} of a snapshot is not a dataset")
    full_spectral = torch.from_numpy(dataset[()]).to(mesh.wavenumbers.device)
    return mesh.decomposition.scatter(full_spectral)


def _append(series: h5py.File, name: str, column: npt.NDArray[Any]) -> None:
    if name not in series:
        series.create_dataset(
            name, data=column, maxshape=(None, *column.shape[1:]), chunks=True
        )
        return
    dataset = _dataset(series, name)
    rows = dataset.shape[0]
    dataset.resize(rows + column.shape[0], axis=0)
    dataset[rows:] = column


def _read(series: h5py.File, name: str) -> torch.Tensor:
    return torch.from_numpy(_dataset(series, name)[()])


def _dataset(series: h5py.File, name: str) -> h5py.Dataset:
    dataset = series[name]
    if not isinstance(dataset, h5py.Dataset):
        raise ValueError(f"time series entry {name!r} is not a dataset")
    return dataset


def _number(attrs: h5py.AttributeManager, name: str) -> float:
    return float(torch.as_tensor(attrs[name]).item())


def _dtype_name(mesh: Mesh) -> str:
    return str(mesh.dtype).removeprefix("torch.")


def _snapshot_path(directory: Path, index: int) -> Path:
    return directory / f"{SNAPSHOT_PREFIX}{index:06d}.h5"


def _latest_snapshot_path(directory: Path) -> Path:
    paths = snapshot_paths(directory)
    if not paths:
        raise FileNotFoundError(f"{directory} holds no snapshot to resume from")
    return paths[-1]


def snapshot_paths(directory: Path) -> list[Path]:
    """Return the snapshots of a directory, in the order of their indices."""
    return [_snapshot_path(directory, index) for index in _snapshot_indices(directory)]


def _snapshot_indices(directory: Path) -> list[int]:
    matches = (SNAPSHOT_NAME.fullmatch(path.name) for path in directory.glob("*.h5"))
    return sorted(int(match[1]) for match in matches if match)


def code_commit() -> str:
    """Return the commit of the code, or an empty string outside a git checkout."""
    package = Path(__file__).resolve().parent
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--show-toplevel", "HEAD"],
            cwd=package,
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError:
        return ""
    if result.returncode != 0:
        return ""
    toplevel, commit = result.stdout.split()
    if Path(toplevel).resolve() / "src" / "specflow" != package:
        return ""
    return commit
