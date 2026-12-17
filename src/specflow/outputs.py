"""The outputs of a simulation in one directory: its snapshots and time series."""

import math
from collections.abc import Collection, Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import numpy.typing as npt
import torch

from specflow.graph.expressions import Capture, Expression
from specflow.graph.with_attributes import WithAttributes
from specflow.graph.plan import Plan
from specflow.mesh import Mesh
from specflow.run_info import (
    RUN_INFO_NAME,
    RunInfo,
    append_resume,
    check_run_info,
    write_run_info,
)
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
    """The requests of one time series, by dataset name, and its interval in time."""

    requests: Mapping[str, Expression | WithAttributes]
    interval: float


class Outputs:
    """The output directory of a simulation, its snapshot interval and time series."""

    def __init__(
        self,
        path: Path | str,
        snapshot_interval: float,
        run_info: RunInfo,
        time_series: Mapping[str, TimeSeries] | None = None,
    ) -> None:
        self.path = Path(path)
        self.snapshot_interval = snapshot_interval
        self.run_info = run_info
        self.time_series = dict(time_series or {})
        Outputs._check_interval("snapshot", snapshot_interval)
        seen: set[str] = set()
        for name, series in self.time_series.items():
            check_name("time series", name)
            file_name = f"{name}.h5"
            if file_name in (
                TIME_STATISTICS_NAME,
                RUN_INFO_NAME,
            ) or SNAPSHOT_NAME.fullmatch(file_name):
                raise ValueError(
                    f"time series name {name!r} clashes with another output file"
                )
            Outputs._check_interval(f"time series {name!r}", series.interval)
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
        """Return the latest snapshot of the directory, loaded onto the mesh."""
        return load_snapshot(latest_snapshot_path(self.path), mesh)

    def open(
        self,
        mesh: Mesh,
        due: Iterable[Collection[str]],
        values: Mapping[str, torch.Tensor],
        resumed: bool = False,
        *,
        timed: bool = False,
    ) -> "OutputWriter":
        """Return the writer of a run, checking the directory and every request.

        The requests may read only the arguments of ``values``, the run's first.
        Besides the sets of time series due, the writer plans all of them at once.
        Their plans are timed if ``timed``.
        """
        attributes = self._attributes(mesh)
        series = {
            name: _SeriesWriter(self.path / f"{name}.h5", time_series, attributes)
            for name, time_series in self.time_series.items()
        }
        sets = {frozenset(names) for names in due if names}
        if series:
            sets.add(frozenset(series))
        plans = {names: self._plan(names, mesh, timed) for names in sets}
        for plan in plans.values():
            unknown = sorted(plan.arguments - values.keys())
            if unknown:
                raise ValueError(
                    f"the {plan.name} reads arguments the state does not have: "
                    f"{', '.join(unknown)}"
                )
        indices = snapshot_indices(self.path)
        info_path = self.path / RUN_INFO_NAME
        if resumed:
            check_run_info(info_path, self.run_info, mesh)
            return OutputWriter(self.path, mesh, series, plans, indices[-1] + 1)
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
        if mesh.decomposition.rank == 0:
            self.path.mkdir(parents=True, exist_ok=True)
            write_run_info(info_path, self.run_info, mesh, code_commit())
        return OutputWriter(self.path, mesh, series, plans, 0)

    def _plan(self, names: frozenset[str], mesh: Mesh, timed: bool) -> Plan:
        requests = {
            request: value.request if isinstance(value, WithAttributes) else value
            for name in sorted(names)
            for request, value in self.time_series[name].requests.items()
        }
        name = f"time series {', '.join(sorted(names))}"
        return Plan(requests, mesh, name=name, timed=timed)

    def _attributes(self, mesh: Mesh) -> dict[str, dict[str, npt.NDArray[Any]]]:
        expressions = {
            f"{request}/{attribute}": expression
            for series in self.time_series.values()
            for request, value in series.requests.items()
            if isinstance(value, WithAttributes)
            for attribute, expression in value.attributes.items()
        }
        if not expressions:
            return {}
        results = Plan(expressions, mesh, name="attributes").evaluate({})
        attributes: dict[str, dict[str, npt.NDArray[Any]]] = {}
        for key, result in results.items():
            request, attribute = key.split("/")
            attributes.setdefault(request, {})[attribute] = result.cpu().numpy()
        return attributes

    @staticmethod
    def _check_interval(kind: str, interval: float) -> None:
        if not (math.isfinite(interval) and interval > 0):
            raise ValueError(
                f"{kind} interval must be positive and finite, got {interval}"
            )


class OutputWriter:
    """The outputs of one run: snapshot numbering and buffered request results."""

    def __init__(
        self,
        path: Path,
        mesh: Mesh,
        series: "Mapping[str, _SeriesWriter]",
        plans: Mapping[frozenset[str], Plan],
        index: int,
    ) -> None:
        self._path = path
        self._mesh = mesh
        self._series = series
        self._plans = plans
        self._index = index

    @property
    def plans(self) -> tuple[Plan, ...]:
        """The plans of the time series, sorted by name."""
        return tuple(sorted(self._plans.values(), key=lambda plan: plan.name))

    @property
    def captures(self) -> frozenset[Capture]:
        """The captures the plans of the requests read."""
        return frozenset().union(*(plan.captures for plan in self._plans.values()))

    def resume(self, values: Mapping[str, torch.Tensor]) -> None:
        """Check the time series at the first ``values`` of a resumed run.

        Their rows after the latest snapshot are cut off.
        """
        with h5py.File(latest_snapshot_path(self._path), "r") as snapshot:
            latest_step = int(read_number(snapshot.attrs, "step"))
            start = read_number(snapshot.attrs, "time")
        if self._series:
            results = self._plans[frozenset(self._series)].evaluate(values)
            for writer in self._series.values():
                writer.check(results)
        if self._mesh.decomposition.rank == 0:
            for writer in self._series.values():
                writer.cut_back(latest_step)
            append_resume(self._path / RUN_INFO_NAME, code_commit(), start)

    def sample(
        self,
        names: Collection[str],
        values: Mapping[str, torch.Tensor],
        time: float,
        step: int,
    ) -> None:
        """Buffer the results of chosen time series, at an output time of theirs."""
        results = self._plans[frozenset(names)].evaluate(values)
        for name in names:
            self._series[name].sample(results, time, step)

    def write(
        self,
        state: Mapping[str, torch.Tensor],
        stochastic_processes: SavedProcesses,
        time: float,
        step: int,
        time_step: float,
    ) -> None:
        """Append the buffered results, then write the snapshot of an output time."""
        columns = [(series, series.columns()) for series in self._series.values()]
        mesh = self._mesh
        gathered = {key: mesh.decomposition.gather(t) for key, t in state.items()}
        if mesh.decomposition.rank == 0:
            self._path.mkdir(parents=True, exist_ok=True)
            for series, series_columns in columns:
                series.append(series_columns)
            write_snapshot(
                snapshot_path(self._path, self._index),
                mesh,
                gathered,
                stochastic_processes,
                time,
                step,
                time_step,
            )
        self._index += 1
        for series in self._series.values():
            series.clear()


class _SeriesWriter:
    """The file of one time series, its interval and its rows buffered on the CPU."""

    def __init__(
        self,
        path: Path,
        series: TimeSeries,
        attributes: Mapping[str, Mapping[str, npt.NDArray[Any]]],
    ) -> None:
        self.path = path
        self._attributes = attributes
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
        with h5py.File(self.path, "r") as series:
            for name in self._buffers:
                stored: dict[str, Any] = dict(read_dataset(series, name).attrs)
                expected = self._attributes.get(name, {})
                if stored.keys() != expected.keys() or not all(
                    np.array_equal(stored[attribute], expected[attribute])
                    for attribute in stored
                ):
                    raise ValueError(
                        f"the time series {self.path.name} has other attributes "
                        f"on the request {name!r} than the run"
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

    def append(self, columns: Mapping[str, torch.Tensor]) -> None:
        if not self._steps:
            return
        with h5py.File(self.path, "a") as series:
            series.attrs["interval"] = self._interval
            _SeriesWriter._append(
                series, "time", np.array(self._times, dtype=np.float64)
            )
            _SeriesWriter._append(series, "step", np.array(self._steps, dtype=np.int64))
            for name, column in columns.items():
                created = name not in series
                _SeriesWriter._append(series, name, column.numpy())
                if created and name in self._attributes:
                    series[name].attrs.update(self._attributes[name])

    def clear(self) -> None:
        self._times.clear()
        self._steps.clear()
        for buffer in self._buffers.values():
            buffer.clear()

    @staticmethod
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
