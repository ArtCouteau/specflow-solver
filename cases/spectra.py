"""The energy spectra a case writes in its time series."""

from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
import numpy.typing as npt
import torch

from specflow.run_info import MESH_GROUP, RUN_INFO_NAME

TIME_SERIES = "time_series"
LANDING_TOLERANCE = 1e-9


@dataclass(frozen=True)
class Spectrum:
    r"""An energy spectrum $E(\kappa_m)$ at one time, with its shell centres."""

    wavenumbers: npt.NDArray[np.float64]
    values: npt.NDArray[np.float64]


def read_column(series: h5py.File, name: str) -> torch.Tensor:
    """Return one dataset of a time series."""
    dataset = series[name]
    if not isinstance(dataset, h5py.Dataset):
        raise ValueError(f"time series entry {name!r} is not a dataset")
    return torch.from_numpy(dataset[()])


def read_spectrum(output: Path, time: float) -> Spectrum:
    """Return the energy spectrum a run wrote at ``time``."""
    with h5py.File(output / f"{TIME_SERIES}.h5", "r") as series:
        times, values = (
            read_column(series, name).numpy() for name in ("time", "energy_spectrum")
        )
    with h5py.File(output / RUN_INFO_NAME, "r") as info:
        length = np.asarray(info[MESH_GROUP].attrs["length"], dtype=np.float64)
    wavenumbers = 2 * np.pi * np.arange(values.shape[-1]) / length
    rows = np.flatnonzero(np.abs(times - time) <= LANDING_TOLERANCE * abs(time))
    if len(rows) == 0:
        raise ValueError(f"the run wrote no spectrum at t = {time}")
    return Spectrum(wavenumbers, values[rows[0]])
