"""The snapshots of a run: their folders, their loading and the offline pass."""

import logging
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

SNAPSHOT_NAME = re.compile("[0-9]+")
DIAGNOSTICS_NAME = "diagnostics.h5"
STATE_NAME = "state.h5"
RESERVED_NAMES = ("time", "step")

logger = logging.getLogger(__name__)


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
    ) -> None:
        self.path = path
        self.state = state
        self.time = time
        self.step = step
        self.time_step = time_step
        self.stochastic_processes = stochastic_processes
        self._diagnostics = diagnostics
        self._mesh = mesh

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
        """Add a diagnostic to the snapshot's diagnostics, refusing a name it holds."""
        check_name("diagnostic", name)
        if name in self._diagnostics:
            raise ValueError(f"{self.path} already holds the diagnostic {name!r}")
        self._diagnostics.add(name)
        if self._mesh.decomposition.rank != 0:
            return
        with h5py.File(self.path / DIAGNOSTICS_NAME, "a") as diagnostics:
            if not diagnostics.attrs:
                diagnostics.attrs.update({"time": self.time, "step": self.step})
            diagnostics.create_dataset(name, data=tensor.cpu().numpy())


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


def load_snapshot(path: Path, mesh: Mesh) -> Snapshot:
    """Return the restart of a snapshot folder, its state scattered onto the mesh."""
    with h5py.File(path / STATE_NAME, "r") as snapshot:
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
        time = read_number(attrs, "time")
        step = int(read_number(attrs, "step"))
        time_step = read_number(attrs, "time_step")
    held = set[str]()
    if (path / DIAGNOSTICS_NAME).is_file():
        with h5py.File(path / DIAGNOSTICS_NAME, "r") as diagnostics:
            held = {str(name) for name in diagnostics}
    return Snapshot(
        path, state, time, step, time_step, stochastic_processes, held, mesh
    )


def write_state(
    path: Path,
    mesh: Mesh,
    state: Mapping[str, torch.Tensor],
    stochastic_processes: Mapping[str, Mapping[str, torch.Tensor]],
    time: float,
    step: int,
    time_step: float,
) -> None:
    """Write the restart of a gathered state, refusing an existing file."""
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
            }
        )
        for key, tensor in state.items():
            snapshot.create_dataset(f"state/{key}", data=tensor.cpu().numpy())
        for name, saved in stochastic_processes.items():
            for key, tensor in saved.items():
                snapshot.create_dataset(
                    f"stochastic_processes/{name}/{key}", data=tensor.cpu().numpy()
                )


def snapshots(directory: Path | str, mesh: Mesh) -> Iterator[Snapshot]:
    """Yield the snapshots of a run holding a restart, in index order, loaded."""
    for path in snapshot_paths(Path(directory)):
        if not (path / STATE_NAME).is_file():
            continue
        try:
            snapshot = load_snapshot(path, mesh)
        except OSError:
            logger.warning(f"snapshot {path.name} cannot be read; skipped")
            continue
        yield snapshot


def check_name(kind: str, name: str) -> None:
    """Refuse an output name ``time``, ``step`` or one with a ``/``."""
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
    """Return the folder of the snapshot of an index in a directory."""
    return directory / f"{index:06d}"


def snapshot_indices(directory: Path) -> list[int]:
    """Return the indices of the snapshot folders of a directory, in order."""
    if not directory.is_dir():
        return []
    return sorted(
        int(path.name)
        for path in directory.iterdir()
        if path.is_dir() and SNAPSHOT_NAME.fullmatch(path.name)
    )


def snapshot_paths(directory: Path) -> list[Path]:
    """Return the snapshot folders of a directory, in the order of their indices."""
    return [snapshot_path(directory, index) for index in snapshot_indices(directory)]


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
