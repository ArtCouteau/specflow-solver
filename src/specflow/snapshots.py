"""The snapshots of a run: their files, their loading and the offline pass over them."""

import re
import subprocess
from collections.abc import Iterable, Iterator, Mapping
from pathlib import Path

import h5py
import torch

from specflow.graph.plan import Plan
from specflow.graph.state import State
from specflow.mesh import Mesh
from specflow.physics.stochastic import (
    StochasticProcess,
    StochasticProcessValues,
    stochastic_processes_read_by,
)

SNAPSHOT_PREFIX = "snapshot_"
SNAPSHOT_NAME = re.compile(rf"{SNAPSHOT_PREFIX}([0-9]+)\.h5")
RESERVED_NAMES = ("time", "step", "commit")


class Snapshot:
    """A snapshot loaded onto a mesh, to which the offline pass writes diagnostics."""

    def __init__(
        self,
        path: Path,
        state: dict[str, torch.Tensor],
        time: float,
        step: int,
        time_step: float,
        stochastic_processes: dict[str, dict[str, torch.Tensor]],
        diagnostics: set[str],
        mesh: Mesh,
        commit: str,
    ) -> None:
        self.path = path
        self.state = state
        self.time = time
        self.step = step
        self.time_step = time_step
        self.stochastic_processes = stochastic_processes
        self._diagnostics = diagnostics
        self._mesh = mesh
        self._commit = commit

    def values(self, state: State) -> dict[str, torch.Tensor]:
        """Return the values of the snapshot, whose variables must be the state's."""
        return state.populate(self.state, self.time)

    def resume_processes(
        self, stochastic_processes: Iterable[StochasticProcess]
    ) -> None:
        """Resume each process from the snapshot, by name."""
        for process in stochastic_processes:
            if process.name not in self.stochastic_processes:
                raise ValueError(
                    f"snapshot {self.path} holds no stochastic process {process.name!r}"
                )
            process.resume(self.stochastic_processes[process.name])

    def write(self, name: str, tensor: torch.Tensor) -> None:
        """Add a diagnostic under ``diagnostics/<name>``, with the code's ``commit``."""
        check_name("diagnostic", name)
        if name in self._diagnostics:
            raise ValueError(f"{self.path} already holds the diagnostic {name!r}")
        self._diagnostics.add(name)
        if self._mesh.decomposition.rank != 0:
            return
        with h5py.File(self.path, "r+") as snapshot:
            dataset = snapshot.create_dataset(
                f"diagnostics/{name}", data=tensor.cpu().numpy()
            )
            dataset.attrs["commit"] = self._commit


def offline_processes(plan: Plan) -> tuple[StochasticProcess, ...]:
    """Return the processes a plan of the offline pass reads, by name.

    A snapshot holds no other capture, so a plan reading one is refused.
    """
    others = sorted(
        capture.name
        for capture in plan.captures
        if not isinstance(capture, StochasticProcessValues)
    )
    if others:
        raise ValueError(
            f"plan {plan.name} reads captures no snapshot holds: {', '.join(others)}"
        )
    return stochastic_processes_read_by(plan.captures)


def load_snapshot(path: Path, mesh: Mesh, commit: str | None = None) -> Snapshot:
    """Return a snapshot, its state by variable, scattered onto the mesh's device."""
    with h5py.File(path, "r") as snapshot:
        attrs = snapshot.attrs
        expected: dict[str, float | str] = {
            "points": mesh.points,
            "length": mesh.length,
            "dimension": mesh.dimension,
        }
        stored: dict[str, float | str] = {
            name: read_number(attrs, name) for name in expected
        }
        expected["dtype"] = dtype_name(mesh)
        stored["dtype"] = str(attrs["dtype"])
        for name, value in expected.items():
            if stored[name] != value:
                raise ValueError(
                    f"snapshot {path} has {name} {stored[name]}, expected {value}"
                )
        fields = read_group(snapshot, "state")
        if any(isinstance(fields[key], h5py.Group) for key in fields):
            raise ValueError(
                f"snapshot {path} holds its state in the older layout "
                "state/<equation>/<variable>, which can no longer be read"
            )
        state = {str(key): _load_field(fields, str(key), mesh) for key in fields}
        stochastic_processes: dict[str, dict[str, torch.Tensor]] = {}
        if "stochastic_processes" in snapshot:
            groups = _groups(snapshot, "stochastic_processes", path)
            stochastic_processes = {
                name: _load_saved(group, f"stochastic_processes/{name}", path)
                for name, group in groups.items()
            }
        diagnostics = snapshot.get("diagnostics")
        held = (
            {str(name) for name in diagnostics}
            if isinstance(diagnostics, h5py.Group)
            else set[str]()
        )
        time = read_number(attrs, "time")
        step = int(read_number(attrs, "step"))
        time_step = read_number(attrs, "time_step")
    return Snapshot(
        path,
        state,
        time,
        step,
        time_step,
        stochastic_processes,
        held,
        mesh,
        code_commit() if commit is None else commit,
    )


def write_snapshot(
    path: Path,
    mesh: Mesh,
    state: Mapping[str, torch.Tensor],
    stochastic_processes: Mapping[str, Mapping[str, torch.Tensor]],
    time: float,
    step: int,
    time_step: float,
    commit: str,
) -> None:
    """Write a new snapshot of a gathered state, refusing an existing file."""
    with h5py.File(path, "w-") as snapshot:
        snapshot.attrs.update(
            {
                "time": time,
                "step": step,
                "time_step": time_step,
                "points": mesh.points,
                "length": mesh.length,
                "dimension": mesh.dimension,
                "dtype": dtype_name(mesh),
                "commit": commit,
            }
        )
        for key, tensor in state.items():
            snapshot.create_dataset(f"state/{key}", data=tensor.cpu().numpy())
        for name, saved in stochastic_processes.items():
            for key, tensor in saved.items():
                snapshot.create_dataset(
                    f"stochastic_processes/{name}/{key}", data=tensor.cpu().numpy()
                )


def snapshots(
    directory: Path | str, mesh: Mesh, indices: Iterable[int] | None = None
) -> Iterator[Snapshot]:
    """Yield the snapshots of a run in index order, each loaded onto the mesh."""
    directory = Path(directory)
    chosen = snapshot_indices(directory) if indices is None else sorted(set(indices))
    paths = [snapshot_path(directory, index) for index in chosen]
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f"{path} does not exist")
    commit = code_commit()
    for path in paths:
        yield load_snapshot(path, mesh, commit)


def check_name(kind: str, name: str) -> None:
    """Refuse an output name ``time``, ``step``, ``commit`` or one with a ``/``."""
    if name in RESERVED_NAMES:
        raise ValueError(f"{kind} name {name!r} is reserved")
    if "/" in name:
        raise ValueError(f"{kind} name {name!r} holds a '/'")


def read_dataset(file: h5py.Group, name: str) -> h5py.Dataset:
    """Return the dataset of an HDF5 file or group, by name."""
    dataset = file.get(name)
    if not isinstance(dataset, h5py.Dataset):
        raise ValueError(f"{file.file.filename} entry {name} is not a dataset")
    return dataset


def read_group(file: h5py.Group, name: str) -> h5py.Group:
    """Return the group of an HDF5 file or group, by name."""
    group = file.get(name)
    if not isinstance(group, h5py.Group):
        raise ValueError(f"{file.file.filename} holds no {name} group")
    return group


def read_number(attrs: h5py.AttributeManager, name: str) -> float:
    """Return a number attribute of an HDF5 file, group or dataset, as a float."""
    return float(torch.as_tensor(attrs[name]).item())


def snapshot_path(directory: Path, index: int) -> Path:
    """Return the path of the snapshot of an index in a directory."""
    return directory / f"{SNAPSHOT_PREFIX}{index:06d}.h5"


def snapshot_indices(directory: Path) -> list[int]:
    """Return the indices of the snapshots of a directory, in increasing order."""
    matches = (SNAPSHOT_NAME.fullmatch(path.name) for path in directory.glob("*.h5"))
    return sorted(int(match[1]) for match in matches if match)


def snapshot_paths(directory: Path) -> list[Path]:
    """Return the snapshots of a directory, in the order of their indices."""
    return [snapshot_path(directory, index) for index in snapshot_indices(directory)]


def latest_snapshot_path(directory: Path) -> Path:
    """Return the snapshot of a directory with the largest index."""
    paths = snapshot_paths(directory)
    if not paths:
        raise FileNotFoundError(f"{directory} holds no snapshot to resume from")
    return paths[-1]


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


def _groups(group: h5py.Group, name: str, path: Path) -> dict[str, h5py.Group]:
    parent = read_group(group, name)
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
    dataset = read_dataset(group, key)
    full_spectral = torch.from_numpy(dataset[()]).to(mesh.device)
    return mesh.decomposition.scatter(full_spectral)


def dtype_name(mesh: Mesh) -> str:
    """Return the name of the mesh's dtype, without its ``torch.`` prefix."""
    return str(mesh.dtype).removeprefix("torch.")
