"""The outputs of a simulation in one directory: its snapshots and gathered files."""

import logging
import math
import shutil
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import numpy.typing as npt
import torch

from specflow.graph.expressions import Capture, Expression
from specflow.graph.plan import Plan
from specflow.graph.requests import Diagnostic, Request
from specflow.graph.with_attributes import WithAttributes
from specflow.mesh import Mesh
from specflow.run_info import (
    RUN_INFO_NAME,
    RunInfo,
    append_resume,
    check_run_info,
    write_run_info,
)
from specflow.snapshots import (
    DIAGNOSTICS_NAME,
    STATE_NAME,
    Snapshot,
    check_name,
    code_commit,
    load_snapshot,
    read_dataset,
    read_number,
    snapshot_indices,
    snapshot_path,
    snapshot_paths,
    write_state,
)

logger = logging.getLogger(__name__)

type SavedProcesses = Mapping[str, Mapping[str, torch.Tensor]]

TIME_STATISTICS_NAME = "time_statistics.h5"


@dataclass(frozen=True)
class Diagnostics:
    """Requests by dataset name, written at the multiples of ``interval``."""

    requests: Mapping[str, Expression | WithAttributes | Request]
    interval: float


@dataclass(frozen=True)
class Restart:
    """The restart of a run, written at the multiples of ``interval`` and at its end."""

    interval: float


type Output = Diagnostics | Restart


class Outputs:
    """The output directory of a simulation and the outputs written to it."""

    def __init__(
        self, path: Path | str, run_info: RunInfo, outputs: Sequence[Output]
    ) -> None:
        self.path = Path(path)
        self.run_info = run_info
        self.outputs = tuple(outputs)
        if sum(isinstance(output, Restart) for output in self.outputs) > 1:
            raise ValueError("the outputs hold more than one restart")
        seen: set[str] = set()
        for output in self.outputs:
            if not (math.isfinite(output.interval) and output.interval > 0):
                raise ValueError(
                    f"output interval must be positive and finite, "
                    f"got {output.interval}"
                )
            if isinstance(output, Restart):
                continue
            if not output.requests:
                raise ValueError("diagnostics hold no request")
            for request in output.requests:
                check_name("request", request)
                if request in seen:
                    raise ValueError(
                        f"request name {request!r} appears in several diagnostics"
                    )
                seen.add(request)

    def snapshot(self, index: int, mesh: Mesh) -> Snapshot:
        """Return the restart of the snapshot of an index, loaded onto the mesh."""
        folder = snapshot_path(self.path, index)
        if not folder.is_dir():
            raise FileNotFoundError(f"snapshot {folder} does not exist")
        if not (folder / STATE_NAME).is_file():
            raise ValueError(f"snapshot {folder} holds no restart to resume from")
        return load_snapshot(folder, mesh)

    def open(
        self,
        mesh: Mesh,
        due: Iterable[Collection[int]],
        values: Mapping[str, torch.Tensor],
        *,
        resumed: bool = False,
        timed: bool = False,
    ) -> "OutputWriter":
        """Return a run's writer, with one plan per set of diagnostics due together."""
        sets = {
            frozenset(
                position
                for position in positions
                if isinstance(self.outputs[position], Diagnostics)
            )
            for positions in due
        }
        plans = {
            positions: self._plan(positions, mesh, timed)
            for positions in sets
            if positions
        }
        for plan in plans.values():
            unknown = sorted(plan.arguments - values.keys())
            if unknown:
                raise ValueError(
                    f"the {plan.name} reads arguments the state does not have: "
                    f"{', '.join(unknown)}"
                )
        if resumed:
            check_run_info(self.path / RUN_INFO_NAME, self.run_info, mesh)
        elif snapshot_indices(self.path):
            raise FileExistsError(
                f"{self.path} already holds snapshots; choose another directory"
            )
        elif mesh.decomposition.rank == 0:
            self.path.mkdir(parents=True, exist_ok=True)
            write_run_info(
                self.path / RUN_INFO_NAME, self.run_info, mesh, code_commit()
            )
        return OutputWriter(
            self.path, mesh, self.outputs, plans, self._attributes(mesh)
        )

    def _plan(self, positions: frozenset[int], mesh: Mesh, timed: bool) -> Plan:
        diagnostics = [self.outputs[position] for position in sorted(positions)]
        requests = {
            request: self._expression(value)
            for output in diagnostics
            if isinstance(output, Diagnostics)
            for request, value in output.requests.items()
        }
        intervals = ", ".join(f"{output.interval:g}" for output in diagnostics)
        return Plan(requests, mesh, name=f"diagnostics every {intervals}", timed=timed)

    def _attributes(self, mesh: Mesh) -> dict[str, dict[str, Any]]:
        expressions: dict[str, Expression] = {}
        attributes: dict[str, dict[str, Any]] = {}
        for output in self.outputs:
            if not isinstance(output, Diagnostics):
                continue
            for name, value in output.requests.items():
                if isinstance(value, WithAttributes):
                    for attribute, expression in value.attributes.items():
                        expressions[f"{name}/{attribute}"] = expression
                    continue
                if isinstance(value, Diagnostic):
                    request = Request(value, value.label(), value.coordinates(mesh))
                elif isinstance(value, Request):
                    request = value
                else:
                    continue
                stored = attributes.setdefault(name, {})
                stored["label"] = request.label
                if request.coordinates:
                    stored["coordinate_names"] = self._strings(
                        coordinate.name for coordinate in request.coordinates
                    )
                    stored["coordinate_labels"] = self._strings(
                        coordinate.label for coordinate in request.coordinates
                    )
                for coordinate in request.coordinates:
                    key = f"coordinate_values_{coordinate.name}"
                    if isinstance(coordinate.values, Expression):
                        expressions[f"{name}/{key}"] = coordinate.values
                    else:
                        stored[key] = self._strings(coordinate.values)
                for attribute, expression in request.attributes.items():
                    expressions[f"{name}/{attribute}"] = expression
        if expressions:
            results = Plan(expressions, mesh, name="attributes").evaluate({})
            for key, result in results.items():
                name, attribute = key.split("/")
                attributes.setdefault(name, {})[attribute] = result.cpu().numpy()
        return attributes

    @staticmethod
    def _expression(value: Expression | WithAttributes | Request) -> Expression:
        if isinstance(value, WithAttributes):
            return value.request
        if isinstance(value, Request):
            return value.expression
        return value

    @staticmethod
    def _strings(strings: Iterable[str]) -> npt.NDArray[Any]:
        return np.array(list(strings), dtype=h5py.string_dtype())


class OutputWriter:
    """The outputs of one run, each stop writing the next snapshot."""

    def __init__(
        self,
        path: Path,
        mesh: Mesh,
        outputs: Sequence[Output],
        plans: Mapping[frozenset[int], Plan],
        attributes: Mapping[str, Mapping[str, Any]],
    ) -> None:
        self._path = path
        self._mesh = mesh
        self._outputs = outputs
        self._plans = plans
        self._attributes = attributes
        self._index = 0

    @property
    def plans(self) -> tuple[Plan, ...]:
        """The plans of the diagnostics, sorted by name."""
        return tuple(sorted(self._plans.values(), key=lambda plan: plan.name))

    @property
    def captures(self) -> frozenset[Capture]:
        """The captures the plans of the requests read."""
        return frozenset().union(*(plan.captures for plan in self._plans.values()))

    def resume(self, index: int, time: float) -> None:
        """Delete the snapshots after ``index``, record the resume, continue past it."""
        if self._mesh.decomposition.rank == 0:
            for later in snapshot_indices(self._path):
                if later > index:
                    folder = snapshot_path(self._path, later)
                    shutil.rmtree(folder)
                    logger.info(f"deleted snapshot {folder}")
            append_resume(self._path / RUN_INFO_NAME, code_commit(), time)
        self._index = index + 1

    def write(
        self,
        due: Collection[int],
        values: Mapping[str, torch.Tensor],
        state: Mapping[str, torch.Tensor],
        stochastic_processes: SavedProcesses,
        time: float,
        step: int,
        time_step: float,
    ) -> None:
        """Write the snapshot of the outputs due, each diagnostic checked finite."""
        diagnostics = frozenset(
            position
            for position in due
            if isinstance(self._outputs[position], Diagnostics)
        )
        restart = any(isinstance(self._outputs[position], Restart) for position in due)
        if not (diagnostics or restart):
            return
        results: dict[str, torch.Tensor] = {}
        if diagnostics:
            evaluated = self._plans[diagnostics].evaluate(values)
            results = {
                name: result.to("cpu", copy=True) for name, result in evaluated.items()
            }
            for name, result in results.items():
                if not torch.isfinite(result).all():
                    raise FloatingPointError(
                        f"request {name!r} is not finite at step {step}, "
                        f"time {time:.6g}"
                    )
        mesh = self._mesh
        gathered = (
            {key: mesh.decomposition.gather(t) for key, t in state.items()}
            if restart
            else {}
        )
        if mesh.decomposition.rank == 0:
            folder = snapshot_path(self._path, self._index)
            folder.mkdir(parents=True)
            if results:
                with h5py.File(folder / DIAGNOSTICS_NAME, "w-") as file:
                    file.attrs.update({"time": time, "step": step})
                    for name, result in results.items():
                        dataset = file.create_dataset(name, data=result.numpy())
                        dataset.attrs.update(self._attributes.get(name, {}))
            if restart:
                write_state(
                    folder / STATE_NAME,
                    mesh,
                    gathered,
                    stochastic_processes,
                    time,
                    step,
                    time_step,
                )
        self._index += 1


def gather(directory: Path | str, name: str, paths: Iterable[str]) -> None:
    """Write a time series of a row per snapshot whose diagnostics hold every path."""
    directory = Path(directory)
    paths = list(paths)
    for path in paths:
        check_name("gathered dataset", path)
    if name in (RUN_INFO_NAME, TIME_STATISTICS_NAME):
        raise ValueError(f"time series name {name!r} clashes with another output file")
    times: list[float] = []
    steps: list[int] = []
    rows: dict[str, list[npt.NDArray[Any]]] = {path: [] for path in paths}
    attributes: dict[str, dict[str, Any]] = {}
    for folder in snapshot_paths(directory):
        file_path = folder / DIAGNOSTICS_NAME
        if not file_path.is_file():
            logger.warning(f"snapshot {folder.name} holds no diagnostics; skipped")
            continue
        try:
            with h5py.File(file_path, "r") as file:
                missing = [path for path in paths if path not in file]
                time = read_number(file.attrs, "time")
                step = int(read_number(file.attrs, "step"))
                row: dict[str, tuple[npt.NDArray[Any], dict[str, Any]]] = {}
                for path in paths:
                    if path in file:
                        dataset = read_dataset(file, path)
                        row[path] = (np.asarray(dataset[()]), dict(dataset.attrs))
        except OSError:
            logger.warning(
                f"snapshot {folder.name} diagnostics cannot be read; skipped"
            )
            continue
        if missing:
            logger.warning(
                f"snapshot {folder.name} holds no {', '.join(missing)}; skipped"
            )
            continue
        times.append(time)
        steps.append(step)
        for path, (value, stored) in row.items():
            first = attributes.setdefault(path, stored)
            if stored.keys() != first.keys() or not all(
                np.array_equal(stored[key], first[key]) for key in stored
            ):
                raise ValueError(
                    f"snapshot {folder.name} has other attributes on {path!r} "
                    f"than the first snapshot gathered"
                )
            if rows[path] and value.shape != rows[path][0].shape:
                raise ValueError(
                    f"snapshot {folder.name} holds {path!r} of shape {value.shape}, "
                    f"expected {rows[path][0].shape} as in the first snapshot gathered"
                )
            rows[path].append(value)
    if not times:
        raise ValueError(f"no snapshot of {directory} holds {', '.join(paths)}")
    with h5py.File(directory / name, "w") as series:
        series.create_dataset("time", data=np.array(times, dtype=np.float64))
        series.create_dataset("step", data=np.array(steps, dtype=np.int64))
        for path in paths:
            dataset = series.create_dataset(path, data=np.stack(rows[path]))
            dataset.attrs.update(attributes[path])
