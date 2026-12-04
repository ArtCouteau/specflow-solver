"""The outputs of a simulation in one directory: snapshots and the time series.

Snapshots are named by a zero-padded index, ``snapshot_000000.h5``, and hold the
spectral state, each variable under ``state/<equation>/<variable>`` with the name of the
equation evolving it, and the metadata as attributes: ``time``, ``step``, ``time_step``
(the time step proposed from the snapshot's state), ``points``, ``length``,
``dimension``, ``dtype`` and ``commit`` (empty unless the package is the
``src/specflow`` of a git checkout). A snapshot also holds what each stochastic process
saved under ``stochastic_processes/<name>/<key>``, and the run writes nothing else into
it; the offline pass, a loop over the snapshots that ``snapshots`` yields, adds
diagnostics under ``diagnostics/<name>``.

A run with requests is the only writer of the time series, ``time_series.h5``: one
resizable dataset each for ``time``, ``step``, ``commit`` (that of the code which
evaluated the row, as in a snapshot) and every request, with one row per evaluation of
the online pass, a result of any shape getting the rows on a leading axis. The results
are buffered on the device and appended at each output time, before its snapshot, so
that a run failing in between leaves rows past the latest snapshot; a resumed run cuts
the series back to the latest snapshot's step and continues it. A run without requests
writes no time series. Fields go through the decomposition's gather and scatter, while
stochastic processes, replicated on every rank, are written as they are and loaded
whole. Only rank 0 writes, and nothing is ever deleted or overwritten but the rows a
resume cuts back.
"""

import math
import re
import subprocess
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import numpy.typing as npt
import torch

from specflow.equation import Equation
from specflow.mesh import Mesh
from specflow.processing.evaluation import Plan, Request
from specflow.terms import State

type SavedProcesses = Mapping[str, Mapping[str, torch.Tensor]]

SNAPSHOT_PREFIX = "snapshot_"
SNAPSHOT_NAME = re.compile(rf"{SNAPSHOT_PREFIX}([0-9]+)\.h5")
TIME_SERIES_NAME = "time_series.h5"
RESERVED_NAMES = ("time", "step", "commit")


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


class Outputs:
    """The output directory of a simulation, its snapshot interval and its requests.

    Args:
        path: The output directory, created if missing.
        snapshot_interval: The time between output times.
        requests: The requests of the online pass, by dataset name, evaluated from
            ``constants`` and the inputs the run provides: ``state``, ``time``,
            ``equations`` and each variable as ``<name>_spectral``. No name is
            ``time``, ``step`` or ``commit`` or holds a ``/``. Each result must be
            complete on rank 0, which writes its own with no gather: a scalar
            replicated on every rank, or a plane gathered onto rank 0.
        requests_interval: The number of steps between evaluations of the requests,
            which happen on the steps that are multiples of it.
        constants: The inputs the case gives once, by name, such as ``mesh``.
    """

    def __init__(
        self,
        path: Path | str,
        snapshot_interval: float,
        requests: Mapping[str, Request] | None = None,
        requests_interval: int = 1,
        constants: Mapping[str, object] | None = None,
    ) -> None:
        if not (math.isfinite(snapshot_interval) and snapshot_interval > 0):
            raise ValueError(
                f"snapshot interval must be positive and finite, "
                f"got {snapshot_interval}"
            )
        if requests_interval < 1:
            raise ValueError(
                f"requests interval must be at least 1, got {requests_interval}"
            )
        self.path = Path(path)
        self.snapshot_interval = snapshot_interval
        self.requests = dict(requests or {})
        for name in self.requests:
            if name in RESERVED_NAMES:
                raise ValueError(f"request name {name!r} is reserved")
            if "/" in name:
                raise ValueError(f"request name {name!r} holds a '/'")
        self.requests_interval = requests_interval
        self.constants = dict(constants or {})

    def latest_snapshot(self, mesh: Mesh) -> Snapshot:
        """Return the latest snapshot of the directory, loaded onto the mesh."""
        return load_snapshot(_latest_snapshot_path(self.path), mesh)

    def open(
        self,
        mesh: Mesh,
        equations: Sequence[Equation],
        state: State,
        time: float,
        resumed: bool = False,
    ) -> "OutputWriter":
        """Return the writer of a run, checking the directory and the requests.

        The plan of the requests is built from ``equations``, those of the run. A
        fresh run refuses a directory that holds snapshots or a time series; a
        resumed run continues the numbering after the latest snapshot, and its time
        series from the latest snapshot's step once the requests, evaluated on
        ``state`` and ``time``, those it starts from, match the shapes of its rows.

        Raises:
            FileExistsError: A fresh run's directory holds snapshots or a time series.
            ValueError: A request is invalid, a constant is named like an input the
                run provides, or a resumed run's time series holds other requests or
                rows of other shapes; nothing is written.
        """
        return OutputWriter(self, mesh, equations, state, time, resumed)


class OutputWriter:
    """The outputs of one run: snapshot numbering and buffered request results.

    ``state`` and ``time`` are those the run starts from, and ``resumed`` is whether
    it continues from the latest snapshot, already written at its start time.
    """

    def __init__(
        self,
        outputs: Outputs,
        mesh: Mesh,
        equations: Sequence[Equation],
        state: State,
        time: float,
        resumed: bool,
    ) -> None:
        self._outputs = outputs
        self._mesh = mesh
        self._equations = tuple(equations)
        self._equation_names = {e.variable: e.name for e in self._equations}
        self._writes = mesh.decomposition.rank == 0
        self._commit = code_commit()
        self._time_series = outputs.path / TIME_SERIES_NAME
        self._times: list[float] = []
        self._steps: list[int] = []
        self._buffers: dict[str, list[torch.Tensor]] = {
            name: [] for name in outputs.requests
        }
        self._plan = self._build_plan() if outputs.requests else None
        self.resumed = resumed
        path = outputs.path
        indices = _snapshot_indices(path)
        if resumed:
            self._index = indices[-1] + 1
            if self._plan is not None:
                self._continue_time_series(self._plan, state, time)
            return
        self._index = 0
        if indices:
            raise FileExistsError(
                f"{path} already holds snapshots; resume or choose another directory"
            )
        if self._time_series.exists():
            raise FileExistsError(
                f"{path} already holds a time series; resume or choose another "
                f"directory"
            )

    def sample(self, state: State, time: float, step: int) -> None:
        """Buffer the request results on the device on the steps of their interval.

        ``state`` is the live state, which the requests read but never keep.
        """
        plan = self._plan
        if plan is None or step % self._outputs.requests_interval:
            return
        self._times.append(time)
        self._steps.append(step)
        for name, result in plan.evaluate(self._inputs(state, time)).items():
            self._buffers[name].append(result.clone())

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
        columns = self._columns()
        mesh = self._mesh
        gathered = {key: mesh.decomposition.gather(t) for key, t in state.items()}
        if self._writes:
            self._outputs.path.mkdir(parents=True, exist_ok=True)
            self._append_rows(columns)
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
        self._times.clear()
        self._steps.clear()
        for buffer in self._buffers.values():
            buffer.clear()

    def _build_plan(self) -> Plan:
        provided = {"state", "time", "equations"}
        provided |= {f"{variable}_spectral" for variable in self._equation_names}
        constants = self._outputs.constants.keys()
        clashes = sorted(provided & constants)
        if clashes:
            raise ValueError(
                f"constants named like inputs the run provides: {', '.join(clashes)}"
            )
        return Plan(self._outputs.requests, provided | constants)

    def _inputs(self, state: State, time: float) -> dict[str, object]:
        inputs: dict[str, object] = {
            **self._outputs.constants,
            "state": state,
            "time": time,
            "equations": self._equations,
        }
        inputs |= {f"{variable}_spectral": t for variable, t in state.items()}
        return inputs

    def _continue_time_series(self, plan: Plan, state: State, time: float) -> None:
        """Check the stored rows against the requests, then cut them back.

        Every rank opens the series to read it, and rank 0 then reopens it to cut it
        back, with nothing ordering the opens: on several ranks, HDF5's file locking
        may refuse the reopen, a limit left while only the serial decomposition
        exists.
        """
        with h5py.File(_latest_snapshot_path(self._outputs.path), "r") as snapshot:
            latest_step = int(_number(snapshot.attrs, "step"))
        shapes: dict[str, tuple[int, ...]] = {}
        if self._time_series.exists():
            with h5py.File(self._time_series, "r") as series:
                shapes = {
                    name: tuple(_dataset(series, name).shape[1:])
                    for name in map(str, series)
                    if name not in RESERVED_NAMES
                }
        if shapes.keys() != self._outputs.requests.keys():
            raise ValueError(
                f"the time series holds the requests {sorted(shapes)}, "
                f"expected {sorted(self._outputs.requests)}"
            )
        for name, result in plan.evaluate(self._inputs(state, time)).items():
            if tuple(result.shape) != shapes[name]:
                raise ValueError(
                    f"the time series holds the request {name!r} in rows of shape "
                    f"{shapes[name]}, expected {tuple(result.shape)}"
                )
        if not self._writes:
            return
        with h5py.File(self._time_series, "r+") as series:
            rows = int((_read(series, "step") <= latest_step).sum())
            for name in series:
                _dataset(series, str(name)).resize(rows, axis=0)

    def _columns(self) -> dict[str, torch.Tensor]:
        if not self._steps:
            return {}
        columns = {
            name: torch.stack(buffer).cpu() for name, buffer in self._buffers.items()
        }
        for row, step in enumerate(self._steps):
            for name, column in columns.items():
                if not torch.isfinite(column[row]).all():
                    raise FloatingPointError(
                        f"request {name!r} is not finite at step {step}, "
                        f"time {self._times[row]:.6g}"
                    )
        return columns

    def _append_rows(self, columns: Mapping[str, torch.Tensor]) -> None:
        if not self._steps:
            return
        commits = len(self._steps) * [self._commit]
        with h5py.File(self._time_series, "a") as series:
            _append(series, "time", np.array(self._times, dtype=np.float64))
            _append(series, "step", np.array(self._steps, dtype=np.int64))
            _append(series, "commit", np.array(commits, dtype=h5py.string_dtype()))
            for name, column in columns.items():
                _append(series, name, column.numpy())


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

    ``state``, ``stochastic_processes``, ``time`` and ``step`` are those of the
    loaded snapshot, and ``path`` is its file.
    """

    def __init__(
        self, path: Path, snapshot: Snapshot, commit: str, writes: bool
    ) -> None:
        self.path = path
        self.state = snapshot.state
        self.stochastic_processes = snapshot.stochastic_processes
        self.time = snapshot.time
        self.step = snapshot.step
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
        yield OfflineSnapshot(path, load_snapshot(path, mesh), commit, writes)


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
