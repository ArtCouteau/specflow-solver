"""The file in which a run describes the mesh and parameters it was built from."""

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import h5py
import numpy as np

from specflow.mesh import Mesh
from specflow.snapshots import dtype_name, read_dataset

INFO_NAME = "info.h5"
MESH_GROUP = "mesh"
RESUMES_GROUP = "resumes"

type Parameters = Mapping[str, Mapping[str, float | int | str]]


@dataclass(frozen=True)
class RunInfo:
    """The parameters a case built its run from, by group and name."""

    parameters: Parameters


def write_run_info(path: Path, run_info: RunInfo, mesh: Mesh, commit: str) -> None:
    """Write the run info of a fresh run, replacing any file left by a failed start."""
    with h5py.File(path, "w") as file:
        file.attrs["commit"] = commit
        for name, attributes in _groups(run_info, mesh).items():
            file.create_group(name).attrs.update(attributes)
        resumes = file.create_group(RESUMES_GROUP)
        resumes.create_dataset(
            "time", shape=(0,), maxshape=(None,), dtype=np.float64, chunks=True
        )
        commits = resumes.create_dataset(
            "commit",
            shape=(0,),
            maxshape=(None,),
            dtype=h5py.string_dtype(),
            chunks=True,
        )
        commits.attrs["label"] = "commit"


def check_run_info(path: Path, run_info: RunInfo, mesh: Mesh) -> None:
    """Check a resumed run against the file."""
    if not path.is_file():
        raise FileNotFoundError(f"{path} does not exist; the run cannot be resumed")
    with h5py.File(path, "r") as file:
        stored = {
            name: {key: _plain(value) for key, value in group.attrs.items()}
            for name, group in file.items()
            if name != RESUMES_GROUP and isinstance(group, h5py.Group)
        }
        expected = {
            name: {key: _plain(value) for key, value in attributes.items()}
            for name, attributes in _groups(run_info, mesh).items()
        }
        if stored != expected:
            raise ValueError(
                f"the run cannot be resumed: {path.name} differs from the run in "
                f"{_differences(stored, expected)}"
            )


def append_resume(path: Path, commit: str, time: float) -> None:
    """Append the start time and commit of a resumed run."""
    with h5py.File(path, "r+") as file:
        resumes = file[RESUMES_GROUP]
        if not isinstance(resumes, h5py.Group):
            raise ValueError(f"{path.name} holds no group {RESUMES_GROUP!r}")
        times = read_dataset(resumes, "time")
        commits = read_dataset(resumes, "commit")
        rows = times.shape[0]
        times.resize(rows + 1, axis=0)
        commits.resize(rows + 1, axis=0)
        times[rows] = time
        commits[rows] = commit


def run_info_rows(run_info: RunInfo, mesh: Mesh) -> list[tuple[str, str, str]]:
    """Return the group, name and value of each run-info entry, the mesh first."""
    return [
        (group, name, f"{value:.6g}" if isinstance(value, float) else f"{value}")
        for group, attributes in _groups(run_info, mesh).items()
        for name, value in attributes.items()
    ]


def _groups(run_info: RunInfo, mesh: Mesh) -> dict[str, Mapping[str, Any]]:
    return {
        MESH_GROUP: {
            "points": mesh.points,
            "length": mesh.length,
            "dimension": mesh.dimension,
            "dtype": dtype_name(mesh),
        },
        **run_info.parameters,
    }


def _plain(value: Any) -> Any:
    return value.item() if isinstance(value, np.generic) else value


def _differences(
    stored: Mapping[str, Mapping[str, Any]], expected: Mapping[str, Mapping[str, Any]]
) -> str:
    names = sorted(
        f"{group}/{key}"
        for group in stored.keys() | expected.keys()
        for key in stored.get(group, {}).keys() | expected.get(group, {}).keys()
        if stored.get(group, {}).get(key) != expected.get(group, {}).get(key)
    )
    return ", ".join(names)
