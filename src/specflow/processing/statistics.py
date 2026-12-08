r"""Statistics over a window of a run's samples, written to a time-statistics file.

The samples come from one source of the run: the rows of one of its time series, which
the online pass wrote, or its snapshots, each holding the diagnostics the offline pass
wrote into it. The window $[t_0, t_1]$ takes the samples with $t_0 \le t \le t_1$. The
time-statistics file, ``time_statistics.h5`` by convention, holds ``mean/<name>`` and
``standard_error/<name>`` for every chosen name, read as stored from ``<name>`` of the
time series or ``diagnostics/<name>`` of the snapshots, and the attributes ``start``,
``end``, ``samples``, ``block_length``, ``commit`` (that of the code writing the file)
and the mesh's ``points``, ``length``, ``dimension`` and ``dtype``, read from the run's
first snapshot. Integer diagnostics, such as counts, are accumulated in float64.

The mean is unweighted over all samples. The standard error splits them into
contiguous blocks of ``block_length`` samples, drops a trailing partial block, and
is $s / \sqrt{B}$, with $s$ the standard deviation of the $B$ block means, $B - 1$ in
its denominator.
"""

import math
from collections.abc import Iterable
from pathlib import Path

import h5py
import numpy as np
import torch

from specflow.snapshots import (
    RESERVED_NAMES,
    code_commit,
    read_dataset,
    read_group,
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
    """Write the time-statistics file of chosen diagnostics over a window of a run.

    Args:
        directory: The output directory of a run.
        time_series: The time series of the run whose rows are read, by file name,
            or ``None`` to read its snapshots.
        path: The time-statistics file, never overwritten.
        names: The diagnostics to average, by name.
        start: The start of the window.
        end: The end of the window.
        block_length: The number of samples in a block.

    Raises:
        FileExistsError: The time-statistics file exists.
        FileNotFoundError: The directory holds no snapshot, or no time series of
            that name when one is chosen.
        ValueError: No name is chosen, the block length is below 1, the time series
            lacks a chosen diagnostic, a snapshot of the window lacks one or holds it
            in another shape than the first snapshot of the window, or the window
            holds fewer than two blocks; nothing is written.
    """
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
    if time_series is None:
        samples = _snapshot_samples(paths, names, start, end)
    else:
        samples = _time_series_samples(
            directory / f"{time_series}.h5", names, start, end
        )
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
            statistics.create_dataset(f"mean/{name}", data=mean.numpy())
            statistics.create_dataset(
                f"standard_error/{name}", data=standard_error.numpy()
            )


def read_window_statistic(path: Path | str) -> dict[str, torch.Tensor]:
    """Return every mean and standard error of a time-statistics file.

    Each is under ``mean/<name>`` or ``standard_error/<name>``, as stored.
    """
    window: dict[str, torch.Tensor] = {}
    with h5py.File(path, "r") as statistics:
        for kind in ("mean", "standard_error"):
            for name in read_group(statistics, kind):
                dataset = read_dataset(statistics, f"{kind}/{name}")
                window[f"{kind}/{name}"] = torch.as_tensor(dataset[()])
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
