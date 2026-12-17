"""Statistics over a window of a run's samples, written to a time-statistics file."""

import math
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import torch

from specflow.snapshots import (
    RESERVED_NAMES,
    code_commit,
    read_dataset,
    read_number,
    snapshot_paths,
)

MESH_ATTRIBUTES = ("points", "length", "dimension", "dtype")


def window_statistic(
    directory: Path | str,
    *,
    time_series: str | None = None,
    path: Path | str,
    names: Iterable[str],
    start: float,
    end: float,
    block_length: int,
) -> None:
    """Write the time-statistics file of chosen diagnostics over a window of a run."""
    directory, path = Path(directory), Path(path)
    names = sorted(set(names))
    if not names:
        raise ValueError("no name is chosen for the window statistic")
    if block_length < 1:
        raise ValueError(f"block length must be at least 1, got {block_length}")
    if path.exists():
        raise FileExistsError(f"{path} already exists; choose another path")
    paths = snapshot_paths(directory)
    if not paths:
        raise FileNotFoundError(f"{directory} holds no snapshot")
    with h5py.File(paths[0], "r") as first:
        mesh = {name: first.attrs[name] for name in MESH_ATTRIBUTES}
    attributes: dict[str, dict[str, Any]] = {name: {} for name in names}
    if time_series is None:
        samples = _snapshot_samples(paths, names, start, end)
    else:
        series_path = directory / f"{time_series}.h5"
        samples = _time_series_samples(series_path, names, start, end)
        with h5py.File(series_path, "r") as series:
            for name in names:
                attributes[name] = dict(series[name].attrs)
    count = len(next(iter(samples.values())))
    if count // block_length < 2:
        raise ValueError(
            f"the window [{start}, {end}] holds {count} samples, "
            f"fewer than two blocks of {block_length}"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w-") as statistics:
        statistics.attrs.update(
            {
                "start": start,
                "end": end,
                "samples": count,
                "block_length": block_length,
                **mesh,
                "commit": code_commit(),
            }
        )
        for name, values in samples.items():
            mean, standard_error = _mean_and_standard_error(
                torch.stack(values), block_length
            )
            mean_dataset = statistics.create_dataset(f"mean/{name}", data=mean.numpy())
            error_dataset = statistics.create_dataset(
                f"standard_error/{name}", data=standard_error.numpy()
            )
            mean_dataset.attrs.update(attributes[name])
            error_dataset.attrs.update(attributes[name])


def write_window_group(
    path: Path | str, group: str, tensors: Mapping[str, torch.Tensor]
) -> None:
    """Write the named tensors a group of a time-statistics file still lacks."""
    with h5py.File(path, "r+") as statistics:
        for name, tensor in tensors.items():
            if f"{group}/{name}" not in statistics:
                statistics.create_dataset(f"{group}/{name}", data=tensor.cpu().numpy())


def read_window_statistic(path: Path | str) -> dict[str, torch.Tensor]:
    """Return every dataset of a time-statistics file, by its path in the file."""
    window: dict[str, torch.Tensor] = {}

    def read(name: str, entry: object) -> None:
        if isinstance(entry, h5py.Dataset):
            window[name] = torch.as_tensor(entry[()])

    with h5py.File(path, "r") as statistics:
        statistics.visititems(read)
    return window


def _time_series_samples(
    path: Path, names: list[str], start: float, end: float
) -> dict[str, list[torch.Tensor]]:
    if not path.is_file():
        raise FileNotFoundError(f"{path} does not exist")
    with h5py.File(path, "r") as series:
        missing = [
            name for name in names if name in RESERVED_NAMES or name not in series
        ]
        if missing:
            raise ValueError(f"{path} holds none of the diagnostics {missing}")
        times = read_dataset(series, "time")[()]
        rows = np.flatnonzero((start <= times) & (times <= end))
        return {
            name: list(torch.as_tensor(read_dataset(series, name)[rows]).unbind())
            for name in names
        }


def _snapshot_samples(
    paths: list[Path], names: list[str], start: float, end: float
) -> dict[str, list[torch.Tensor]]:
    samples: dict[str, list[torch.Tensor]] = {name: [] for name in names}
    for path in paths:
        with h5py.File(path, "r") as snapshot:
            if not start <= read_number(snapshot.attrs, "time") <= end:
                continue
            missing = [name for name in names if f"diagnostics/{name}" not in snapshot]
            if missing:
                raise ValueError(f"{path} holds none of the diagnostics {missing}")
            for name in names:
                dataset = read_dataset(snapshot, f"diagnostics/{name}")
                values = torch.as_tensor(dataset[()])
                held = samples[name]
                if held and values.shape != held[0].shape:
                    raise ValueError(
                        f"{path} holds the diagnostic {name!r} in shape "
                        f"{tuple(values.shape)}, expected {tuple(held[0].shape)} "
                        f"as in the first snapshot of the window"
                    )
                held.append(values)
    return samples


def _mean_and_standard_error(
    samples: torch.Tensor, block_length: int
) -> tuple[torch.Tensor, torch.Tensor]:
    if not samples.is_floating_point():
        samples = samples.to(torch.float64)
    blocks = samples.shape[0] // block_length
    used = samples[: blocks * block_length].unflatten(0, (blocks, block_length))
    block_means = used.mean(dim=1)
    standard_error = block_means.std(dim=0, correction=1).div_(math.sqrt(blocks))
    return samples.mean(dim=0), standard_error
