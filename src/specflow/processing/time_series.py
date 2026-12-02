"""The time series of chosen diagnostics, stacked over the snapshots of a run.

The time series file, ``time_series.h5`` in the run's directory, holds ``time``,
``step`` and each chosen diagnostic, read from ``diagnostics/<name>`` of every snapshot,
one row per snapshot in time order; a diagnostic of any shape, a slice or a profile as
much as a scalar, gets the snapshots on a leading axis, and keeps the attributes of its
dataset in the first snapshot.
"""

from collections.abc import Iterable
from pathlib import Path

import h5py
import numpy as np

from specflow.outputs import TIME_SERIES_NAME, snapshot_paths


def time_series(directory: Path | str, names: Iterable[str]) -> None:
    """Write the time series of chosen diagnostics over every snapshot of a directory.

    Args:
        directory: The output directory of a run.
        names: The names of the diagnostics to stack.

    Raises:
        FileExistsError: The time series file exists.
        FileNotFoundError: The directory holds no snapshot.
        ValueError: A name is absent from a snapshot; nothing is written.
    """
    directory = Path(directory)
    names = tuple(names)
    path = directory / TIME_SERIES_NAME
    if path.exists():
        raise FileExistsError(f"{path} already exists; remove it to rebuild it")
    paths = snapshot_paths(directory)
    if not paths:
        raise FileNotFoundError(f"{directory} holds no snapshot")
    times: list[float] = []
    steps: list[int] = []
    rows: dict[str, list[np.ndarray]] = {name: [] for name in names}
    attributes: dict[str, dict[str, object]] = {}
    for snapshot_path in paths:
        with h5py.File(snapshot_path, "r") as snapshot:
            for name in names:
                dataset = snapshot.get(f"diagnostics/{name}")
                if not isinstance(dataset, h5py.Dataset):
                    raise ValueError(f"{snapshot_path} holds no diagnostic {name!r}")
                rows[name].append(np.asarray(dataset[()]))
                attributes.setdefault(name, dict(dataset.attrs))
            times.append(float(np.asarray(snapshot.attrs["time"])))
            steps.append(int(np.asarray(snapshot.attrs["step"])))
    with h5py.File(path, "w-") as series:
        series.create_dataset("time", data=np.array(times, dtype=np.float64))
        series.create_dataset("step", data=np.array(steps, dtype=np.int64))
        for name in names:
            dataset = series.create_dataset(name, data=np.stack(rows[name]))
            dataset.attrs.update(attributes[name])
