"""Statistics over a window of a run's samples, written to a time-statistics file."""

import math
from collections.abc import Iterable, Mapping
from pathlib import Path

import h5py
import numpy as np
import torch

from specflow.graph.requests import Diagnostic
from specflow.run_info import MESH_GROUP, INFO_NAME
from specflow.snapshots import RESERVED_NAMES, code_commit, read_dataset, read_group

MESH_ATTRIBUTES = ("points", "length", "dimension", "dtype")


def window_statistic(
    directory: Path | str,
    *,
    time_series: str,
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
    with h5py.File(directory / INFO_NAME, "r") as run_info:
        mesh_group = read_group(run_info, MESH_GROUP)
        mesh = {name: mesh_group.attrs[name] for name in MESH_ATTRIBUTES}
    series_path = directory / f"{time_series}.h5"
    samples = _time_series_samples(series_path, names, start, end)
    with h5py.File(series_path, "r") as series:
        attributes = {name: dict(series[name].attrs) for name in names}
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
    path: Path | str, group: str, scales: Mapping[str, tuple[Diagnostic, torch.Tensor]]
) -> None:
    """Write the labelled values a group of a time-statistics file still lacks."""
    with h5py.File(path, "r+") as statistics:
        for name, (diagnostic, tensor) in scales.items():
            if f"{group}/{name}" not in statistics:
                dataset = statistics.create_dataset(
                    f"{group}/{name}", data=tensor.cpu().numpy()
                )
                dataset.attrs["label"] = diagnostic.label()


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
