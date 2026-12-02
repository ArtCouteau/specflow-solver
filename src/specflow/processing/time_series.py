"""The time series of chosen diagnostics, stacked over the snapshots of a run.

The time series file, ``time_series.h5`` in the run's directory, holds ``time``,
``step`` and each chosen diagnostic, one row per snapshot in time order, leaving out
the snapshots a resumed run superseded; a diagnostic of any shape, a slice or a
profile as much as a scalar, gets the snapshots on a leading axis, and keeps the
attributes of its dataset in the first snapshot.
"""

from collections.abc import Iterable
from pathlib import Path

import h5py
import numpy as np

from specflow.outputs import TIME_SERIES_NAME, current_snapshot_paths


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
    paths = current_snapshot_paths(directory)
    if not paths:
        raise FileNotFoundError(f"{directory} holds no snapshot")
    rows: list[tuple[float, int, dict[str, np.ndarray]]] = []
    attributes: dict[str, dict[str, object]] = {}
    for snapshot_path in paths:
        with h5py.File(snapshot_path, "r") as snapshot:
            values: dict[str, np.ndarray] = {}
            for name in names:
                dataset = snapshot.get(f"diagnostics/{name}")
                if not isinstance(dataset, h5py.Dataset):
                    raise ValueError(f"{snapshot_path} holds no diagnostic {name!r}")
                values[name] = np.asarray(dataset[()])
                attributes.setdefault(name, dict(dataset.attrs))
            time = float(np.asarray(snapshot.attrs["time"]))
            step = int(np.asarray(snapshot.attrs["step"]))
        rows.append((time, step, values))
    with h5py.File(path, "w-") as series:
        series.create_dataset("time", data=np.array([row[0] for row in rows]))
        series.create_dataset("step", data=np.array([row[1] for row in rows]))
        for name in names:
            dataset = series.create_dataset(
                name, data=np.stack([row[2][name] for row in rows])
            )
            dataset.attrs.update(attributes[name])
