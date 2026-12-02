"""Snapshots and the diagnostics time series of a simulation, in one directory.

Snapshots are named by a zero-padded index, ``snapshot_000000.h5``, and hold the
spectral state, each variable under ``state/<equation>/<variable>`` with the name of the
equation evolving it, and the metadata as attributes: ``time``, ``step``, ``time_step``
(the time step proposed from the snapshot's state), ``points``, ``length``,
``dimension``, ``dtype`` and ``commit`` (empty unless the package is the
``src/specflow`` of a git checkout). A snapshot also holds what each stochastic process
saved under ``stochastic_processes/<name>/<key>``, each sampled diagnostic, evaluated at
its sample time, under ``diagnostics/<name>``, as does each diagnostic the offline
pass writes after the run into a snapshot that ``snapshots`` yields, and, when there
are any, the shell centres and mode counts under ``shells/wavenumbers`` and
``shells/counts``. A run with diagnostics creates the time series, ``time_series.h5``,
at its first output time; it holds one resizable dataset each for ``time``, ``step``
and every diagnostic, with one row per evaluation up to the latest snapshot's step:
each output time appends its rows before writing its snapshot, so that a run failing
in between leaves rows past the latest snapshot, which resume refuses. A run without
diagnostics writes no time series, leaving its name to the one built after the run.
Fields go through the decomposition's gather and scatter, while stochastic processes,
replicated on every rank, are written as they are and loaded whole. Only rank 0
writes, and nothing is ever deleted or overwritten.
"""

import math
import re
import subprocess
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path

import h5py
import torch

from specflow.mesh import Mesh
from specflow.processing.spectra import Shells
from specflow.terms import State

type Diagnostic = Callable[[State, float], torch.Tensor]
type SavedProcesses = Mapping[str, Mapping[str, torch.Tensor]]

SNAPSHOT_PREFIX = "snapshot_"
SNAPSHOT_NAME = re.compile(rf"{SNAPSHOT_PREFIX}([0-9]+)\.h5")
TIME_SERIES_NAME = "time_series.h5"
RESERVED_NAMES = ("time", "step")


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
    """The output directory of a simulation, its snapshot interval and diagnostics.

    Args:
        path: The output directory, created if missing.
        snapshot_interval: The time between output times.
        diagnostics: Functions of (state, time), by name, written to the time series.
        diagnostics_interval: The number of steps between diagnostic evaluations,
            which happen on the steps that are multiples of it.
        sampled: Functions of (state, time), by name, evaluated at each sample
            time, which is each output time, and written into its snapshot. Their
            names are disjoint from those of ``diagnostics``, and no name of
            either holds a ``/``.
    """

    def __init__(
        self,
        path: Path | str,
        snapshot_interval: float,
        diagnostics: Mapping[str, Diagnostic] | None = None,
        diagnostics_interval: int = 1,
        sampled: Mapping[str, Diagnostic] | None = None,
    ) -> None:
        if not (math.isfinite(snapshot_interval) and snapshot_interval > 0):
            raise ValueError(
                f"snapshot interval must be positive and finite, "
                f"got {snapshot_interval}"
            )
        if diagnostics_interval < 1:
            raise ValueError(
                f"diagnostics interval must be at least 1, got {diagnostics_interval}"
            )
        self.path = Path(path)
        self.snapshot_interval = snapshot_interval
        self.diagnostics = dict(diagnostics or {})
        self.diagnostics_interval = diagnostics_interval
        self.sampled = dict(sampled or {})
        for name in RESERVED_NAMES:
            if name in self.diagnostics:
                raise ValueError(f"diagnostic name {name!r} is reserved")
            if name in self.sampled:
                raise ValueError(f"sampled diagnostic name {name!r} is reserved")
        for name in (*self.diagnostics, *self.sampled):
            if "/" in name:
                raise ValueError(f"diagnostic name {name!r} holds a '/'")
        shared = sorted(self.sampled.keys() & self.diagnostics.keys())
        if shared:
            raise ValueError(
                f"sampled diagnostic names {shared} are also in the time series"
            )

    def latest_snapshot(self, mesh: Mesh) -> Snapshot:
        """Return the latest snapshot of the directory, loaded onto the mesh."""
        return load_snapshot(_latest_snapshot_path(self.path), mesh)

    def open(
        self,
        mesh: Mesh,
        equations: Mapping[str, str],
        resumed: bool = False,
    ) -> "OutputWriter":
        """Return the writer of a run, checking the directory.

        ``equations`` maps each variable to the name of the equation evolving it. A
        fresh run refuses a directory that holds snapshots or a time series; a
        resumed run continues the latest snapshot.
        """
        return OutputWriter(self, mesh, equations, resumed)


class OutputWriter:
    """The outputs of one run: snapshot numbering and buffered diagnostics.

    ``resumed`` is whether the run continues from the latest snapshot, already
    written at its start time.
    """

    def __init__(
        self,
        outputs: Outputs,
        mesh: Mesh,
        equations: Mapping[str, str],
        resumed: bool,
    ) -> None:
        self._outputs = outputs
        self._mesh = mesh
        self._equations = dict(equations)
        self._writes = mesh.decomposition.rank == 0
        self._commit = code_commit()
        self._time_series = outputs.path / TIME_SERIES_NAME
        self._times: list[float] = []
        self._steps: list[int] = []
        self._buffers: dict[str, list[torch.Tensor]] = {
            name: [] for name in outputs.diagnostics
        }
        self.resumed = resumed
        if resumed:
            self._index = self._check_resume()
        else:
            self._index = 0
            self._check_fresh()
        self._shells: dict[str, torch.Tensor] = {}
        if outputs.sampled:
            shells = Shells(mesh)
            self._shells = {
                "wavenumbers": shells.wavenumbers.cpu(),
                "counts": shells.counts.cpu(),
            }

    def sample(self, state: State, time: float, step: int) -> None:
        """Buffer copies of the diagnostics on device on an evaluation step."""
        if not self._outputs.diagnostics or step % self._outputs.diagnostics_interval:
            return
        self._times.append(time)
        self._steps.append(step)
        for name, diagnostic in self._outputs.diagnostics.items():
            self._buffers[name].append(diagnostic(state, time).clone())

    def write(
        self,
        state: State,
        stochastic_processes: SavedProcesses,
        time: float,
        step: int,
        time_step: float,
    ) -> None:
        """Append the buffered diagnostics, then write the snapshot of an output time.

        ``stochastic_processes`` holds what each stochastic process saved, by name.
        The output time is a sample time, at which the sampled diagnostics are
        evaluated.

        Raises:
            FloatingPointError: A buffered or a sampled diagnostic is not finite;
                nothing is written.
        """
        columns = self._columns()
        sampled = self._sampled(state, time, step)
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
                        f"state/{self._equations[key]}/{key}",
                        data=tensor.cpu().numpy(),
                    )
                for name, saved in stochastic_processes.items():
                    for key, tensor in saved.items():
                        snapshot.create_dataset(
                            f"stochastic_processes/{name}/{key}",
                            data=tensor.cpu().numpy(),
                        )
                for name, tensor in sampled.items():
                    snapshot.create_dataset(f"diagnostics/{name}", data=tensor.numpy())
                for name, tensor in self._shells.items():
                    snapshot.create_dataset(f"shells/{name}", data=tensor.numpy())
        self._index += 1
        self._times.clear()
        self._steps.clear()
        for buffer in self._buffers.values():
            buffer.clear()

    def _check_fresh(self) -> None:
        path = self._outputs.path
        if _snapshot_indices(path):
            raise FileExistsError(
                f"{path} already holds snapshots; resume or choose another directory"
            )
        if self._time_series.exists():
            raise FileExistsError(
                f"{path} already holds a time series; resume or choose another "
                f"directory"
            )

    def _check_resume(self) -> int:
        latest = _latest_snapshot_path(self._outputs.path)
        with h5py.File(latest, "r") as snapshot:
            latest_step = int(_number(snapshot.attrs, "step"))
            group = snapshot.get("diagnostics")
            sampled = set(group) if isinstance(group, h5py.Group) else set[str]()
        if sampled != set(self._outputs.sampled):
            raise ValueError(
                f"the latest snapshot holds the sampled diagnostics "
                f"{sorted(sampled)}, expected {sorted(self._outputs.sampled)}"
            )
        if self._outputs.diagnostics or self._time_series.exists():
            self._check_time_series(latest_step)
        return _snapshot_indices(self._outputs.path)[-1] + 1

    def _check_time_series(self, latest_step: int) -> None:
        with h5py.File(self._time_series, "r") as series:
            stored = set(series) - set(RESERVED_NAMES)
            steps = _read(series, "step") if "step" in series else torch.zeros(0)
        if steps.numel() and steps.max().item() > latest_step:
            raise ValueError(
                f"the time series holds rows up to step {int(steps.max().item())}, "
                f"past the latest snapshot's step {latest_step}"
            )
        if stored != set(self._outputs.diagnostics):
            raise ValueError(
                f"the time series holds the diagnostics {sorted(stored)}, "
                f"expected {sorted(self._outputs.diagnostics)}"
            )

    def _columns(self) -> dict[str, torch.Tensor]:
        if not self._steps:
            return {}
        columns = {
            name: torch.stack(buffer).cpu() for name, buffer in self._buffers.items()
        }
        self._check_finite(columns)
        return columns

    def _sampled(self, state: State, time: float, step: int) -> dict[str, torch.Tensor]:
        sampled: dict[str, torch.Tensor] = {}
        for name, diagnostic in self._outputs.sampled.items():
            value = diagnostic(state, time).cpu()
            if not torch.isfinite(value).all():
                raise FloatingPointError(
                    f"sampled diagnostic {name!r} is not finite at step {step}, "
                    f"time {time:.6g}"
                )
            sampled[name] = value
        return sampled

    def _append_rows(self, columns: Mapping[str, torch.Tensor]) -> None:
        if not self._steps:
            return
        with h5py.File(self._time_series, "a") as series:
            _append(series, "time", torch.tensor(self._times, dtype=torch.float64))
            _append(series, "step", torch.tensor(self._steps, dtype=torch.int64))
            for name, column in columns.items():
                _append(series, name, column)

    def _check_finite(self, columns: Mapping[str, torch.Tensor]) -> None:
        for row in range(len(self._steps)):
            for name, column in columns.items():
                if not torch.isfinite(column[row]).all():
                    raise FloatingPointError(
                        f"diagnostic {name!r} is not finite at step "
                        f"{self._steps[row]}, time {self._times[row]:.6g}"
                    )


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


def _append(series: h5py.File, name: str, column: torch.Tensor) -> None:
    if name not in series:
        series.create_dataset(
            name, data=column.numpy(), maxshape=(None, *column.shape[1:]), chunks=True
        )
        return
    dataset = series[name]
    if not isinstance(dataset, h5py.Dataset):
        raise ValueError(f"time series entry {name!r} is not a dataset")
    rows = dataset.shape[0]
    dataset.resize(rows + column.shape[0], axis=0)
    dataset[rows:] = column.numpy()


def _read(series: h5py.File, name: str) -> torch.Tensor:
    dataset = series[name]
    if not isinstance(dataset, h5py.Dataset):
        raise ValueError(f"time series entry {name!r} is not a dataset")
    return torch.from_numpy(dataset[()])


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
