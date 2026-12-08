"""The snapshots of a run: their files, their loading and the offline pass over them.

Snapshots are named by a zero-padded index, ``snapshot_000000.h5``, and hold the
spectral state, each variable under ``state/<variable>``, and the metadata as
attributes: ``time``, ``step``, ``time_step`` (the time step proposed from the
snapshot's state), ``points``, ``length``, ``dimension``, ``dtype`` and ``commit``
(empty unless the package is the ``src/specflow`` of a git checkout). A snapshot also
holds what each stochastic process saved under ``stochastic_processes/<name>/<key>``,
and the run writes nothing else into it; the offline pass, a loop over the snapshots
that ``snapshots`` yields, adds diagnostics under ``diagnostics/<name>``. Fields go
through the decomposition's gather and scatter, while stochastic processes, replicated
on every rank, are written as they are and loaded whole. Only rank 0 writes, and
nothing in a snapshot is ever deleted or overwritten.
"""

import re
import subprocess
from collections.abc import Iterable, Iterator, Mapping
from pathlib import Path

import h5py
import torch

from specflow.graph.inputs import State, bind
from specflow.mesh import Mesh

SNAPSHOT_PREFIX = "snapshot_"
SNAPSHOT_NAME = re.compile(rf"{SNAPSHOT_PREFIX}([0-9]+)\.h5")
RESERVED_NAMES = ("time", "step", "commit")


class Snapshot:
    """A snapshot loaded onto a mesh, to which the offline pass writes diagnostics.

    ``path`` is its file, ``state`` holds each variable, ``time``, ``step`` and
    ``time_step``, the time step proposed from the state, are its metadata, and
    ``stochastic_processes`` holds what each stochastic process saved, by name, on the
    CPU. ``inputs`` holds what a run binds at the snapshot, from ``bind``, for a plan.
    """

    def __init__(
        self,
        path: Path,
        state: dict[str, torch.Tensor],
        time: float,
        step: int,
        time_step: float,
        stochastic_processes: dict[str, dict[str, torch.Tensor]],
        inputs: dict[str, torch.Tensor],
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
        self.inputs = inputs
        self._diagnostics = diagnostics
        self._mesh = mesh
        self._commit = commit

    def write(self, name: str, tensor: torch.Tensor) -> None:
        """Add a diagnostic under ``diagnostics/<name>``, with the code's ``commit``.

        Every rank checks the name; rank 0 writes the tensor as it is.

        Raises:
            ValueError: The name is reserved, holds a ``/`` or is already held by the
                snapshot; nothing is written.
        """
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


def load_snapshot(path: Path, mesh: Mesh, commit: str | None = None) -> Snapshot:
    """Return a snapshot, its state by variable, scattered onto the mesh's device.

    The stochastic processes, replicated on every rank, are loaded whole on the CPU.
    ``commit`` is the code's commit its diagnostics are written with, ``code_commit()``
    by default.

    Raises:
        ValueError: The snapshot was written on a mesh of other points, length,
            dimension or dtype, holds its state in the older layout
            ``state/<equation>/<variable>``, or a stochastic process saved no
            ``values``.
    """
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
        expected["dtype"] = _dtype_name(mesh)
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
    for name, saved in stochastic_processes.items():
        if "values" not in saved:
            raise ValueError(
                f"snapshot {path} entry stochastic_processes/{name} misses the key "
                "'values'"
            )
    values = {name: saved["values"] for name, saved in stochastic_processes.items()}
    return Snapshot(
        path,
        state,
        time,
        step,
        time_step,
        stochastic_processes,
        bind(mesh, state, time, time_step, values),
        held,
        mesh,
        code_commit() if commit is None else commit,
    )


def write_snapshot(
    path: Path,
    mesh: Mesh,
    state: State,
    stochastic_processes: Mapping[str, Mapping[str, torch.Tensor]],
    time: float,
    step: int,
    time_step: float,
    commit: str,
) -> None:
    """Write a new snapshot of a gathered state, refusing an existing file.

    ``stochastic_processes`` holds what each stochastic process saved, by name.
    """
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
    chosen = snapshot_indices(directory) if indices is None else sorted(set(indices))
    paths = [snapshot_path(directory, index) for index in chosen]
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f"{path} does not exist")
    commit = code_commit()
    for path in paths:
        yield load_snapshot(path, mesh, commit)


def check_name(kind: str, name: str) -> None:
    """Refuse a name of an output, ``time``, ``step``, ``commit`` or one with a ``/``.

    Raises:
        ValueError: The name is reserved or holds a ``/``.
    """
    if name in RESERVED_NAMES:
        raise ValueError(f"{kind} name {name!r} is reserved")
    if "/" in name:
        raise ValueError(f"{kind} name {name!r} holds a '/'")


def read_dataset(file: h5py.Group, name: str) -> h5py.Dataset:
    """Return the dataset of an HDF5 file or group, by name.

    Raises:
        ValueError: The entry is missing or is not a dataset.
    """
    dataset = file.get(name)
    if not isinstance(dataset, h5py.Dataset):
        raise ValueError(f"{file.file.filename} entry {name} is not a dataset")
    return dataset


def read_group(file: h5py.Group, name: str) -> h5py.Group:
    """Return the group of an HDF5 file or group, by name.

    Raises:
        ValueError: The entry is missing or is not a group.
    """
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
    """Return the snapshot of a directory with the largest index.

    Raises:
        FileNotFoundError: The directory holds no snapshot.
    """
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


def _dtype_name(mesh: Mesh) -> str:
    return str(mesh.dtype).removeprefix("torch.")
