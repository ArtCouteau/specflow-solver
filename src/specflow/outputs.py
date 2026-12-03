"""The snapshots of a simulation, in one directory, and the offline pass over them.

Snapshots are named by a zero-padded index, ``snapshot_000000.h5``, and hold the
spectral state, each variable under ``state/<equation>/<variable>`` with the name of the
equation evolving it, and the metadata as attributes: ``time``, ``step``, ``time_step``
(the time step proposed from the snapshot's state), ``points``, ``length``,
``dimension``, ``dtype`` and ``commit`` (empty unless the package is the
``src/specflow`` of a git checkout). A snapshot also holds what each stochastic process
saved under ``stochastic_processes/<name>/<key>``. The run writes nothing else: each
diagnostic is added after the run under ``diagnostics/<name>`` by the offline pass, a
loop over the snapshots that ``snapshots`` yields, and the time series,
``time_series.h5``, is built from those diagnostics. Resume reads the state of the
latest snapshot alone. Fields go through the decomposition's gather and scatter, while
stochastic processes, replicated on every rank, are written as they are and loaded
whole. Only rank 0 writes, and nothing is ever deleted or overwritten.
"""

import math
import re
import subprocess
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path

import h5py
import torch

from specflow.mesh import Mesh
from specflow.terms import State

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
    """The output directory of a simulation and its snapshot interval.

    Args:
        path: The output directory, created if missing.
        snapshot_interval: The time between output times.
    """

    def __init__(self, path: Path | str, snapshot_interval: float) -> None:
        if not (math.isfinite(snapshot_interval) and snapshot_interval > 0):
            raise ValueError(
                f"snapshot interval must be positive and finite, "
                f"got {snapshot_interval}"
            )
        self.path = Path(path)
        self.snapshot_interval = snapshot_interval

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
        resumed run continues the numbering after the latest snapshot.
        """
        return OutputWriter(self, mesh, equations, resumed)


class OutputWriter:
    """The snapshots of one run, numbered after those already in the directory.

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
        self.resumed = resumed
        path = outputs.path
        indices = _snapshot_indices(path)
        if resumed:
            self._index = indices[-1] + 1
            return
        self._index = 0
        if indices:
            raise FileExistsError(
                f"{path} already holds snapshots; resume or choose another directory"
            )
        if (path / TIME_SERIES_NAME).exists():
            raise FileExistsError(
                f"{path} already holds a time series; resume or choose another "
                f"directory"
            )

    def write(
        self,
        state: State,
        stochastic_processes: SavedProcesses,
        time: float,
        step: int,
        time_step: float,
    ) -> None:
        """Write the snapshot of an output time.

        ``stochastic_processes`` holds what each stochastic process saved, by name.
        """
        mesh = self._mesh
        gathered = {key: mesh.decomposition.gather(t) for key, t in state.items()}
        if self._writes:
            self._outputs.path.mkdir(parents=True, exist_ok=True)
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
        self._index += 1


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
