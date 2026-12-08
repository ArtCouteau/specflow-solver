"""The outputs of a simulation in one directory: its snapshots and time series.

The snapshots and their layout are those of ``specflow.snapshots``. A run is the only
writer of its time series, each in its own file ``<name>.h5``: one resizable dataset
each for ``time``, ``step``, ``commit`` (that of the code which evaluated the row, as
in a snapshot) and every request of that time series, with one row per output time of
its interval, a result of any shape getting the rows on a leading axis, and the
interval as the attribute ``interval``. The time series due at an output time are
evaluated in one pass, and their results are buffered on the CPU and appended at each
snapshot, before it is written, so that a run failing in between leaves rows past the
latest snapshot; a resumed run cuts every time series back to the latest snapshot's
step and continues it. Only rank 0 writes, and nothing is ever deleted or overwritten
but the rows a resume cuts back.
"""

import math
from collections.abc import Collection, Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import numpy.typing as npt
import torch

from specflow.graph.expressions import Expression
from specflow.graph.inputs import State
from specflow.graph.plan import Plan
from specflow.mesh import Mesh
from specflow.snapshots import (
    RESERVED_NAMES,
    SNAPSHOT_NAME,
    Snapshot,
    check_name,
    code_commit,
    latest_snapshot_path,
    load_snapshot,
    read_dataset,
    read_number,
    snapshot_indices,
    snapshot_path,
    write_snapshot,
)

type SavedProcesses = Mapping[str, Mapping[str, torch.Tensor]]

TIME_STATISTICS_NAME = "time_statistics.h5"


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
            check_name("time series", name)
            file_name = f"{name}.h5"
            if file_name == TIME_STATISTICS_NAME or SNAPSHOT_NAME.fullmatch(file_name):
                raise ValueError(
                    f"time series name {name!r} clashes with another output file"
                )
            _check_interval(f"time series {name!r}", series.interval)
            if not series.requests:
                raise ValueError(f"time series {name!r} holds no request")
            for request in series.requests:
                check_name("request", request)
                if request in seen:
                    raise ValueError(
                        f"request name {request!r} appears in several time series"
                    )
                seen.add(request)

    def latest_snapshot(self, mesh: Mesh) -> Snapshot:
        """Return the latest snapshot of the directory, loaded onto the mesh.

        Raises:
            FileNotFoundError: The directory holds no snapshot.
        """
        return load_snapshot(latest_snapshot_path(self.path), mesh)

    def open(
        self,
        mesh: Mesh,
        inputs: Mapping[str, torch.Tensor],
        due: Iterable[Collection[str]],
        resumed: bool = False,
    ) -> "OutputWriter":
        """Return the writer of a run, checking the directory and every request.

        ``inputs`` are those the run binds at its start, by name; ``due`` holds each
        set of time series, by name, due together at an output time of the run, and
        one plan is built for each non-empty one, over the union of their requests, on
        the mesh. A fresh run refuses a directory that holds snapshots or any of the
        time series; a resumed run continues the numbering after the latest snapshot,
        and cuts each time series back to the latest snapshot's step, once its
        interval matches the stored one and its requests, evaluated on ``inputs``,
        match the shapes of its rows.

        Raises:
            FileExistsError: A fresh run's directory holds snapshots or one of the
                time series.
            ValueError: A request reads an input the run does not bind, or a resumed
                run's time series has another interval or holds other requests or
                rows of other shapes; nothing is written.
        """
        series = {
            name: _SeriesWriter(self.path / f"{name}.h5", time_series)
            for name, time_series in self.time_series.items()
        }
        sets = {frozenset(names) for names in due if names}
        if resumed:
            sets.add(frozenset(series))
        plans = {names: self._plan(names, mesh) for names in sets}
        for names, plan in plans.items():
            missing = sorted(plan.input_names - inputs.keys())
            if missing:
                raise ValueError(
                    f"the time series {', '.join(sorted(names))} read inputs the run "
                    f"does not bind: {', '.join(missing)}"
                )
        indices = snapshot_indices(self.path)
        commit = code_commit()
        if resumed:
            with h5py.File(latest_snapshot_path(self.path), "r") as snapshot:
                latest_step = int(read_number(snapshot.attrs, "step"))
            results = plans[frozenset(series)].evaluate(**inputs)
            for writer in series.values():
                writer.check(results)
            if mesh.decomposition.rank == 0:
                for writer in series.values():
                    writer.cut_back(latest_step)
            return OutputWriter(self.path, mesh, series, plans, indices[-1] + 1, commit)
        if indices:
            raise FileExistsError(
                f"{self.path} already holds snapshots; resume or choose another "
                f"directory"
            )
        for writer in series.values():
            if writer.path.exists():
                raise FileExistsError(
                    f"{self.path} already holds the time series {writer.path.name}; "
                    f"resume or choose another directory"
                )
        return OutputWriter(self.path, mesh, series, plans, 0, commit)

    def _plan(self, names: frozenset[str], mesh: Mesh) -> Plan:
        requests = {
            request: value
            for name in sorted(names)
            for request, value in self.time_series[name].requests.items()
        }
        return Plan(requests, mesh, name=f"time series {', '.join(sorted(names))}")


class OutputWriter:
    """The outputs of one run: snapshot numbering and buffered request results.

    Args:
        path: The output directory.
        mesh: The mesh of the run.
        series: The file of each time series, by name.
        plans: The plan of each set of time series due together at an output time.
        index: The index of the next snapshot.
        commit: The code's commit, written with every row and snapshot.
    """

    def __init__(
        self,
        path: Path,
        mesh: Mesh,
        series: "Mapping[str, _SeriesWriter]",
        plans: Mapping[frozenset[str], Plan],
        index: int,
        commit: str,
    ) -> None:
        self._path = path
        self._mesh = mesh
        self._series = series
        self._plans = plans
        self._index = index
        self._commit = commit

    def sample(
        self,
        names: Collection[str],
        inputs: Mapping[str, torch.Tensor],
        time: float,
        step: int,
    ) -> None:
        """Buffer the results of chosen time series, at an output time of theirs.

        ``names`` are those of the time series, one of the non-empty sets given as
        due, and ``inputs`` are those the run binds, holding the live state, which the
        requests read but never keep.
        """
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
        if mesh.decomposition.rank == 0:
            self._path.mkdir(parents=True, exist_ok=True)
            for series, series_columns in columns:
                series.append(series_columns, self._commit)
            write_snapshot(
                snapshot_path(self._path, self._index),
                mesh,
                gathered,
                stochastic_processes,
                time,
                step,
                time_step,
                self._commit,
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
                interval = read_number(series.attrs, "interval")
                if interval != self._interval:
                    raise ValueError(
                        f"the time series {self.path.name} has the interval "
                        f"{interval}, expected {self._interval}"
                    )
                shapes = {
                    name: tuple(read_dataset(series, name).shape[1:])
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
            steps = read_dataset(series, "step")[()]
            rows = int((steps <= latest_step).sum())
            for name in series:
                read_dataset(series, str(name)).resize(rows, axis=0)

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


def _append(series: h5py.File, name: str, column: npt.NDArray[Any]) -> None:
    if name not in series:
        series.create_dataset(
            name, data=column, maxshape=(None, *column.shape[1:]), chunks=True
        )
        return
    dataset = read_dataset(series, name)
    rows = dataset.shape[0]
    dataset.resize(rows + column.shape[0], axis=0)
    dataset[rows:] = column
