"""The export of a run: one file, ``export.h5``, laid out in netCDF-4's data model.

This docstring is the layout ``specflow-scope`` reads; ``export_version`` changes
whenever it does.

Root attributes: ``commit``, the commit the run started from; ``export_version``,
the version of this layout, an integer. The case is not recorded: the run's
directory names it.

Groups, in creation order (tracked): ``info`` first, the run info, then one group
per listed file, named after its stem, in the order the case lists them. A group
copies its file: its attributes, datasets and subgroups, under the same names
(``mean/`` and ``standard_error/`` of a time-statistics file, ``resumes/`` of the
info). The info holds the mesh and the parameters as attributes of its subgroups,
and in ``resumes/`` the start time and commit of each resume, the commits labelled
``commit`` in plain text.

Datasets: each keeps the attributes its file gives it (``edges``, ``axis``,
``index``...), except the stored coordinates, which become dimension scales.
``label`` is the TeX symbol of the value, or its words where it has no symbol, also
written as ``long_name``.

Coordinates: a dimension scale is a dataset at the top of the group, named after
what its values are in words (``wavenumber``, ``x``), with its own
``label`` and ``long_name``, and attached to every axis that uses it, in that group
and its subgroups. A name holds one set of values within a group, and groups never
share a coordinate. A group holding ``time`` makes it the scale of the leading axis
of every other dataset in it and its subgroups, labelled $t$; ``step`` is a plain
dataset over ``time``, labelled $n$. String coordinates, such as the component
directions, hold their names. A symmetric tensor, such as the Reynolds stress, is
flattened over one ``component`` axis of its independent pairs,
``xx yy zz xy xz yz``.

Datasets above about 1 MB are compressed with gzip and shuffle. A dataset without
a label, or with an axis that has no coordinate, is exported anyway with a warning
naming it; netCDF forbids mixing scaled and unscaled axes, so a dataset missing a
coordinate gets no dimension scale at all, and its axes read as ``phony_dim``s.
"""

from specflow.logs import logger
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import numpy.typing as npt

from specflow.run_info import INFO_NAME
from specflow.snapshots import RESERVED_NAMES

EXPORT_NAME = "export.h5"
EXPORT_VERSION = 1
COMPRESSION_THRESHOLD = 1_000_000
TIME = "time"
TIME_LABEL = "$t$"
STEP = "step"
STEP_LABEL = "$n$"
COORDINATE_NAMES = "coordinate_names"
COORDINATE_LABELS = "coordinate_labels"
COORDINATE_VALUES = "coordinate_values_"


@dataclass(frozen=True)
class _Coordinate:
    name: str
    label: str
    values: npt.NDArray[Any]


@dataclass(frozen=True)
class _Copied:
    name: str
    dataset: h5py.Dataset
    coordinates: tuple[_Coordinate, ...]
    time: h5py.Dataset | None


def export(directory: Path | str, names: Sequence[str]) -> None:
    """Write the export of a run, overwriting it, from its info and the listed files."""
    directory = Path(directory)
    stems = [Path(name).stem for name in (INFO_NAME, *names)]
    if len(set(stems)) < len(stems):
        raise ValueError(f"the exported files repeat a name: {', '.join(stems)}")
    with h5py.File(directory / INFO_NAME, "r") as info:
        commit = str(info.attrs["commit"])
    with h5py.File(directory / EXPORT_NAME, "w", track_order=True) as file:
        file.attrs.update({"commit": commit, "export_version": EXPORT_VERSION})
        for name in (INFO_NAME, *names):
            _write_group(file, directory / name)


def dataset_attributes(
    label: str, coordinates: Sequence[tuple[str, str, npt.NDArray[Any] | Sequence[str]]]
) -> dict[str, Any]:
    """Return the attributes from which the export labels a dataset and its axes."""
    attributes: dict[str, Any] = {"label": label}
    if coordinates:
        attributes[COORDINATE_NAMES] = _strings(name for name, _, _ in coordinates)
        attributes[COORDINATE_LABELS] = _strings(label for _, label, _ in coordinates)
    for name, _, values in coordinates:
        attributes[COORDINATE_VALUES + name] = (
            values if isinstance(values, np.ndarray) else _strings(values)
        )
    return attributes


def add_to_export(directory: Path | str, name: str) -> None:
    """Add a file's group to the export of a run, replacing any of the same name."""
    directory = Path(directory)
    with h5py.File(directory / EXPORT_NAME, "r+") as file:
        if Path(name).stem in file:
            del file[Path(name).stem]
        _write_group(file, directory / name)


def _write_group(file: h5py.File, path: Path) -> None:
    copied: list[_Copied] = []
    with h5py.File(path, "r") as source:
        group = file.create_group(path.stem, track_order=True)
        _copy(source, group, None, copied)
    scales: dict[str, h5py.Dataset] = {}
    for entry in copied:
        described = path.name == INFO_NAME or entry.name in RESERVED_NAMES
        if not described and "label" not in entry.dataset.attrs:
            logger.warning(f"Dataset {entry.dataset.name} has no label")
        _attach(group, entry, scales)


def _copy(
    source: h5py.Group,
    target: h5py.Group,
    time: h5py.Dataset | None,
    copied: list[_Copied],
) -> None:
    target.attrs.update(source.attrs)
    times = source.get(TIME)
    if isinstance(times, h5py.Dataset):
        time = _copy_dataset(times, target, TIME)[0]
        time.make_scale(TIME)
        if "label" not in time.attrs:
            time.attrs["label"] = TIME_LABEL
            time.attrs["long_name"] = TIME_LABEL
    for name, entry in source.items():
        if isinstance(entry, h5py.Group):
            subgroup = target.create_group(name, track_order=True)
            _copy(entry, subgroup, time, copied)
        elif isinstance(entry, h5py.Dataset) and name != TIME:
            dataset, coordinates = _copy_dataset(entry, target, name)
            if name == STEP and "label" not in dataset.attrs:
                dataset.attrs.update({"label": STEP_LABEL, "long_name": STEP_LABEL})
            copied.append(_Copied(name, dataset, coordinates, time))


def _copy_dataset(
    source: h5py.Dataset, target: h5py.Group, name: str
) -> tuple[h5py.Dataset, tuple[_Coordinate, ...]]:
    attributes = dict(source.attrs)
    coordinates = _coordinates(attributes, source.name or name)
    compressed = source.nbytes > COMPRESSION_THRESHOLD
    dataset = target.create_dataset(
        name,
        data=source[()],
        dtype=source.dtype,
        compression="gzip" if compressed else None,
        shuffle=compressed,
    )
    if "label" in attributes:
        attributes["long_name"] = attributes["label"]
    dataset.attrs.update(attributes)
    return dataset, coordinates


def _coordinates(attributes: dict[str, Any], name: str) -> tuple[_Coordinate, ...]:
    names = [str(value) for value in attributes.pop(COORDINATE_NAMES, ())]
    labels = [str(value) for value in attributes.pop(COORDINATE_LABELS, ())]
    values = {
        key.removeprefix(COORDINATE_VALUES): np.asarray(attributes.pop(key))
        for key in list(attributes)
        if key.startswith(COORDINATE_VALUES)
    }
    missing = [coordinate for coordinate in names if coordinate not in values]
    if len(labels) != len(names) or missing:
        logger.warning(
            f"Dataset {name} stores incomplete coordinates; "
            "exported without dimension scales"
        )
        return ()
    return tuple(
        _Coordinate(coordinate, label, values[coordinate])
        for coordinate, label in zip(names, labels, strict=True)
    )


def _attach(group: h5py.Group, entry: _Copied, scales: dict[str, h5py.Dataset]) -> None:
    dataset = entry.dataset
    name = dataset.name or ""
    leading = [] if entry.time is None or dataset.ndim == 0 else [entry.time]
    axes = dataset.ndim - len(leading)
    if len(entry.coordinates) != axes:
        logger.warning(
            f"Dataset {name} has {len(entry.coordinates)} coordinates for {axes} axes"
            f"{' besides time' if leading else ''}; exported without dimension scales"
        )
        return
    chosen = [
        *leading,
        *(_scale(group, coordinate, scales, name) for coordinate in entry.coordinates),
    ]
    attached: list[h5py.Dataset] = []
    for axis, scale in enumerate(chosen):
        if scale is None:
            return
        if scale.shape != (dataset.shape[axis],):
            logger.warning(
                f"Dataset {name} has {dataset.shape[axis]} values on axis {axis}, its "
                f"coordinate {scale.name} {scale.shape[0]}; exported without "
                "dimension scales"
            )
            return
        attached.append(scale)
    for axis, scale in enumerate(attached):
        dataset.dims[axis].attach_scale(scale)


def _scale(
    group: h5py.Group,
    coordinate: _Coordinate,
    scales: dict[str, h5py.Dataset],
    dataset: str,
) -> h5py.Dataset | None:
    name = coordinate.name
    if name not in scales:
        if name in group or name in RESERVED_NAMES:
            logger.warning(
                f"Coordinate {name!r} of {dataset} clashes with a dataset "
                f"of {group.name}; exported without dimension scales"
            )
            return None
        values = coordinate.values
        if values.dtype.kind in "OSU":
            values = np.array([str(value) for value in values.flat], dtype=object)
            scale = group.create_dataset(name, data=values, dtype=h5py.string_dtype())
        else:
            scale = group.create_dataset(name, data=values)
        scale.make_scale(name)
        scale.attrs.update({"label": coordinate.label, "long_name": coordinate.label})
        scales[name] = scale
        return scale
    scale = scales[name]
    if str(scale.attrs["label"]) != coordinate.label or _plain(scale[()]) != _plain(
        coordinate.values
    ):
        logger.warning(
            f"Coordinate {name!r} of {dataset} differs from the one of the "
            f"same name in {group.name}; exported without dimension scales"
        )
        return None
    return scale


def _strings(strings: Iterable[str]) -> npt.NDArray[Any]:
    return np.array(list(strings), dtype=h5py.string_dtype())


def _plain(values: npt.NDArray[Any]) -> list[Any]:
    return [
        value.decode() if isinstance(value, bytes) else value for value in values.flat
    ]
