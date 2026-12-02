"""The snapshots of a simulation, in one directory.

Snapshots are named by a zero-padded index, ``snapshot_000000.h5``, and hold the
metadata as attributes: ``time``, ``step``, ``time_step`` (the time step proposed from
the snapshot's state), ``points``, ``length``, ``dimension``, ``dtype`` and ``commit``
(empty unless the package is the ``src/specflow`` of a git checkout). Every snapshot
holds each named diagnostic expression of the catalogue, evaluated at its output time,
under ``diagnostics/<name>``, with its constants and what reading it needs as
attributes, and, when an expression uses a profile, the shell centres and mode counts
under ``shells/wavenumbers`` and ``shells/counts``. Every snapshot, or only the
snapshot at the end of each run, holds the spectral state, each variable under
``state/<equation>/<variable>`` with the name of the equation evolving it, and what
each stochastic process saved under ``stochastic_processes/<name>/<key>``; a resumed
run starts from the latest snapshot holding them and numbers its snapshots after the
last one. Nothing is written to a time series during a run: the passes of the
processing package build the time series and the window statistic from the snapshots
afterwards, ignoring the snapshots a resumed run superseded, and ``Outputs.evaluate``
adds new diagnostic expressions to the snapshots holding the state. Fields go
through the decomposition's gather and scatter, while stochastic processes,
replicated on every rank, are written as they are and loaded whole. Only rank 0
writes, and nothing stored is ever deleted or overwritten.
"""

import logging
import math
import re
import subprocess
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import h5py
import torch

from specflow import catalogue
from specflow.equation import Equation
from specflow.mesh import Mesh
from specflow.processing.spectra import Shells
from specflow.terms import State

if TYPE_CHECKING:
    from specflow.simulation import Simulation

logger = logging.getLogger(__name__)

type SavedProcesses = Mapping[str, Mapping[str, torch.Tensor]]
type StatePlacement = Literal["final", "every"]

SNAPSHOT_PREFIX = "snapshot_"
SNAPSHOT_NAME = re.compile(rf"{SNAPSHOT_PREFIX}([0-9]+)\.h5")
TIME_SERIES_NAME = "time_series.h5"
TIME_STATISTICS_NAME = "time_statistics.h5"
RESERVED_NAMES = ("time", "step")
STATE_PLACEMENTS = ("final", "every")


@dataclass(frozen=True)
class Snapshot:
    """A state loaded from a snapshot, with its time, step and proposed time step.

    ``equations`` maps each variable to the name of the equation it was stored
    under, and ``stochastic_processes`` holds what each stochastic process saved, by
    name, on the CPU.
    """

    state: dict[str, torch.Tensor]
    time: float
    step: int
    time_step: float
    equations: dict[str, str]
    stochastic_processes: dict[str, dict[str, torch.Tensor]]


class Outputs:
    """The output directory of a simulation, its snapshot interval and diagnostics.

    Args:
        path: The output directory, created if missing.
        snapshot_interval: The time between output times.
        expressions: Mappings from names to diagnostic expressions of the catalogue,
            each computed at each output time and written into its snapshot. Their
            names are unique across the mappings, and none holds a ``/``.
        state: Where the state and the stochastic processes go: into the snapshot
            at the end of each run only (``"final"``) or into every snapshot
            (``"every"``).
    """

    def __init__(
        self,
        path: Path | str,
        snapshot_interval: float,
        expressions: Iterable[Mapping[str, catalogue.Diagnostic]] = (),
        state: StatePlacement = "final",
    ) -> None:
        if not (math.isfinite(snapshot_interval) and snapshot_interval > 0):
            raise ValueError(
                f"snapshot interval must be positive and finite, "
                f"got {snapshot_interval}"
            )
        self.path = Path(path)
        self.snapshot_interval = snapshot_interval
        if state not in STATE_PLACEMENTS:
            raise ValueError(f"state must be one of {STATE_PLACEMENTS}, got {state!r}")
        self.state = state
        self.expressions: dict[str, catalogue.Diagnostic] = {}
        for mapping in expressions:
            for name, expression in mapping.items():
                if name in self.expressions:
                    raise ValueError(f"diagnostic name {name!r} used twice")
                self.expressions[name] = expression
        self.constants = {
            name: catalogue.constants(expression)
            for name, expression in self.expressions.items()
        }
        _check_names(self.expressions)

    def latest_snapshot(self, mesh: Mesh) -> Snapshot:
        """Return the latest snapshot holding the state, loaded onto the mesh.

        Raises:
            FileNotFoundError: No snapshot of the directory holds the state.
        """
        return load_snapshot(_latest_state_path(self.path), mesh)

    @torch.inference_mode()
    def evaluate(
        self, simulation: "Simulation", expressions: Mapping[str, catalogue.Diagnostic]
    ) -> None:
        """Add new diagnostics to each snapshot of the directory holding the state.

        Each such snapshot's state and stochastic processes are loaded into the
        simulation rebuilt by the case, whose stochastic processes are left at the
        last one, and each diagnostic is written under ``diagnostics/<name>`` with
        its attributes, as an online run writes it, with the shells when a
        diagnostic uses them and the snapshot lacks them. Snapshots without the
        state are skipped with a log line.

        Raises:
            ValueError: A name is reserved or holds a ``/``, a snapshot already
                holds a requested name, a diagnostic reads what the equations
                cannot provide, a snapshot was written on another mesh, or it
                lacks a stochastic process of the simulation. Only the last two
                are raised after a snapshot was written.
            FloatingPointError: A diagnostic is not finite; the snapshots before
                keep their new diagnostics.
        """
        _check_names(expressions)
        constants = {
            name: catalogue.constants(expression)
            for name, expression in expressions.items()
        }
        mesh = simulation.mesh
        plan = catalogue.resolve(expressions, simulation.equations, mesh)
        paths = snapshot_paths(self.path)
        for path in paths:
            with h5py.File(path, "r") as snapshot:
                group = snapshot.get("diagnostics")
                stored = set(group) if isinstance(group, h5py.Group) else set[str]()
            for name in sorted(stored & expressions.keys()):
                raise ValueError(
                    f"snapshot {path} already holds the diagnostic {name!r}"
                )
        shells = Shells(mesh)
        for path in paths:
            with h5py.File(path, "r") as snapshot:
                holds_state = "state" in snapshot
            if not holds_state:
                logger.info(f"skipping {path.name}, which holds no state")
                continue
            loaded = load_snapshot(path, mesh)
            for process in simulation.stochastic_processes:
                saved = loaded.stochastic_processes.get(process.name)
                if saved is None:
                    raise ValueError(
                        f"snapshot {path} lacks the stochastic process {process.name!r}"
                    )
                process.resume(saved)
            context = catalogue.Context(
                mesh, shells, loaded.state, loaded.time, simulation.equations
            )
            evaluated = _evaluate(plan, context, loaded.step)
            if mesh.decomposition.rank != 0:
                continue
            with h5py.File(path, "a") as snapshot:
                _write_diagnostics(snapshot, evaluated, expressions, constants, mesh)
                if plan.uses_shells and "shells" not in snapshot:
                    _write_shells(snapshot, shells)

    def open(
        self,
        mesh: Mesh,
        equations: Sequence[Equation],
        resumed: bool = False,
    ) -> "OutputWriter":
        """Return the writer of a run, checking the directory and resolving the plan.

        A fresh run refuses a directory that holds snapshots, a time series or a
        window statistic; a resumed run continues the latest snapshot holding the
        state, numbering its snapshots after the last one. The plan of the
        diagnostic expressions is logged.

        Raises:
            ValueError: A diagnostic expression reads a variable or a contribution
                that the equations cannot provide, or the latest snapshot holding
                the state of a resumed run lacks one of the diagnostic
                expressions; it may hold more, added by ``evaluate``.
            FileExistsError: The directory of a fresh run holds snapshots, a time
                series or a window statistic.
        """
        return OutputWriter(self, mesh, equations, resumed)


class OutputWriter:
    """The outputs of one run: snapshot numbering and diagnostic evaluation.

    ``resumed`` is whether the run continues from the latest snapshot holding the
    state, already written at its start time.
    """

    def __init__(
        self,
        outputs: Outputs,
        mesh: Mesh,
        equations: Sequence[Equation],
        resumed: bool,
    ) -> None:
        self._outputs = outputs
        self._mesh = mesh
        self._equation_list = tuple(equations)
        self._equations = {equation.variable: equation.name for equation in equations}
        self._plan = catalogue.resolve(outputs.expressions, equations, mesh)
        if outputs.expressions:
            logger.info(str(self._plan))
        self._writes = mesh.decomposition.rank == 0
        self._commit = code_commit()
        self.resumed = resumed
        if resumed:
            self._index = self._check_resume()
        else:
            self._index = 0
            self._check_fresh()
        self._shells = Shells(mesh)

    def write(
        self,
        state: State,
        stochastic_processes: SavedProcesses,
        time: float,
        step: int,
        time_step: float,
        final: bool,
    ) -> None:
        """Write the snapshot of an output time, with its diagnostics.

        ``stochastic_processes`` holds what each stochastic process saved, by name,
        written with the state into every snapshot or only into the ``final`` one of
        the run.

        Raises:
            FloatingPointError: A diagnostic is not finite; nothing is written.
        """
        evaluated = self._evaluated(state, time, step)
        mesh = self._mesh
        holds_state = final or self._outputs.state == "every"
        gathered = {
            key: mesh.decomposition.gather(tensor)
            for key, tensor in state.items()
            if holds_state
        }
        saved = stochastic_processes if holds_state else {}
        if self._writes:
            self._outputs.path.mkdir(parents=True, exist_ok=True)
            path = _snapshot_path(self._outputs.path, self._index)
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
                        "commit": self._commit,
                    }
                )
                for key, tensor in gathered.items():
                    snapshot.create_dataset(
                        f"state/{self._equations[key]}/{key}",
                        data=tensor.cpu().numpy(),
                    )
                for name, process in saved.items():
                    for key, tensor in process.items():
                        snapshot.create_dataset(
                            f"stochastic_processes/{name}/{key}",
                            data=tensor.cpu().numpy(),
                        )
                _write_diagnostics(
                    snapshot,
                    evaluated,
                    self._outputs.expressions,
                    self._outputs.constants,
                    mesh,
                )
                if self._plan.uses_shells:
                    _write_shells(snapshot, self._shells)
        self._index += 1

    def _check_fresh(self) -> None:
        path = self._outputs.path
        if _snapshot_indices(path):
            raise FileExistsError(
                f"{path} already holds snapshots; resume or choose another directory"
            )
        for name in (TIME_SERIES_NAME, TIME_STATISTICS_NAME):
            if (path / name).exists():
                raise FileExistsError(
                    f"{path} already holds {name}; choose another directory"
                )

    def _check_resume(self) -> int:
        with h5py.File(_latest_state_path(self._outputs.path), "r") as snapshot:
            group = snapshot.get("diagnostics")
            stored = set(group) if isinstance(group, h5py.Group) else set[str]()
        missing = set(self._outputs.expressions) - stored
        if missing:
            raise ValueError(
                f"the latest snapshot holding the state lacks the diagnostics "
                f"{sorted(missing)}"
            )
        return _snapshot_indices(self._outputs.path)[-1] + 1

    def _evaluated(
        self, state: State, time: float, step: int
    ) -> dict[str, torch.Tensor]:
        context = catalogue.Context(
            self._mesh, self._shells, state, time, self._equation_list
        )
        return _evaluate(self._plan, context, step)


def _check_names(names: Iterable[str]) -> None:
    for name in names:
        if name in RESERVED_NAMES:
            raise ValueError(f"diagnostic name {name!r} is reserved")
        if "/" in name:
            raise ValueError(f"diagnostic name {name!r} holds a '/'")


def _evaluate(
    plan: catalogue.Plan, context: catalogue.Context, step: int
) -> dict[str, torch.Tensor]:
    evaluated: dict[str, torch.Tensor] = {}
    for name, value in plan.evaluate(context).items():
        value = value.cpu()
        if not torch.isfinite(value).all():
            raise FloatingPointError(
                f"diagnostic {name!r} is not finite at step {step}, "
                f"time {context.time:.6g}"
            )
        evaluated[name] = value
    return evaluated


def _write_diagnostics(
    snapshot: h5py.File,
    evaluated: Mapping[str, torch.Tensor],
    expressions: Mapping[str, catalogue.Diagnostic],
    constants: Mapping[str, Mapping[str, float]],
    mesh: Mesh,
) -> None:
    for name, tensor in evaluated.items():
        dataset = snapshot.create_dataset(f"diagnostics/{name}", data=tensor.numpy())
        dataset.attrs.update(constants[name])
        dataset.attrs.update(expressions[name].attributes(mesh))


def _write_shells(snapshot: h5py.File, shells: Shells) -> None:
    snapshot.create_dataset("shells/wavenumbers", data=shells.wavenumbers.cpu().numpy())
    snapshot.create_dataset("shells/counts", data=shells.counts.cpu().numpy())


def load_snapshot(path: Path, mesh: Mesh) -> Snapshot:
    """Return a snapshot, its state by variable, scattered onto the mesh's device.

    The stochastic processes, replicated on every rank, are loaded whole on the CPU.

    Raises:
        ValueError: The snapshot was written on a mesh of other points, length,
            dimension or dtype.
    """
    with h5py.File(path, "r") as snapshot:
        attrs = snapshot.attrs
        expected: dict[str, float | str] = {
            "points": mesh.points,
            "length": mesh.length,
            "dimension": mesh.dimension,
        }
        stored: dict[str, float | str] = {
            name: _number(attrs, name) for name in expected
        }
        expected["dtype"] = _dtype_name(mesh)
        stored["dtype"] = str(attrs["dtype"])
        for name, value in expected.items():
            if stored[name] != value:
                raise ValueError(
                    f"snapshot {path} has {name} {stored[name]}, expected {value}"
                )
        state: dict[str, torch.Tensor] = {}
        equations: dict[str, str] = {}
        for equation, group in _groups(snapshot, "state", path).items():
            for key in group:
                state[str(key)] = _load_field(group, str(key), mesh)
                equations[str(key)] = equation
        stochastic_processes: dict[str, dict[str, torch.Tensor]] = {}
        if "stochastic_processes" in snapshot:
            groups = _groups(snapshot, "stochastic_processes", path)
            stochastic_processes = {
                name: _load_saved(group, f"stochastic_processes/{name}", path)
                for name, group in groups.items()
            }
        return Snapshot(
            state,
            _number(attrs, "time"),
            int(_number(attrs, "step")),
            _number(attrs, "time_step"),
            equations,
            stochastic_processes,
        )


def _groups(group: h5py.Group, name: str, path: Path) -> dict[str, h5py.Group]:
    parent = group.get(name)
    if not isinstance(parent, h5py.Group):
        raise ValueError(f"snapshot {path} holds no {name} group")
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
    dataset = group[key]
    if not isinstance(dataset, h5py.Dataset):
        raise ValueError(f"state key {key!r} of a snapshot is not a dataset")
    full_spectral = torch.from_numpy(dataset[()]).to(mesh.wavenumbers.device)
    return mesh.decomposition.scatter(full_spectral)


def _number(attrs: h5py.AttributeManager, name: str) -> float:
    return float(torch.as_tensor(attrs[name]).item())


def _dtype_name(mesh: Mesh) -> str:
    return str(mesh.dtype).removeprefix("torch.")


def _snapshot_path(directory: Path, index: int) -> Path:
    return directory / f"{SNAPSHOT_PREFIX}{index:06d}.h5"


def _latest_state_path(directory: Path) -> Path:
    for path in reversed(snapshot_paths(directory)):
        with h5py.File(path, "r") as snapshot:
            if "state" in snapshot:
                return path
    raise FileNotFoundError(
        f"{directory} holds no snapshot holding the state to resume from"
    )


def snapshot_paths(directory: Path) -> list[Path]:
    """Return the snapshots of a directory, in the order of their indices."""
    return [_snapshot_path(directory, index) for index in _snapshot_indices(directory)]


def current_snapshot_paths(directory: Path) -> list[Path]:
    """Return the snapshots of a directory that no resumed run superseded, in order.

    A snapshot is superseded when a later-numbered one is not later in time: a
    resumed run went back to an earlier snapshot holding the state and wrote over
    its time range again. The snapshots kept are in time order.
    """
    paths = snapshot_paths(directory)
    kept: list[Path] = []
    earliest_later = math.inf
    for path in reversed(paths):
        with h5py.File(path, "r") as snapshot:
            time = _number(snapshot.attrs, "time")
        if time < earliest_later:
            kept.append(path)
        earliest_later = min(earliest_later, time)
    return kept[::-1]


def _snapshot_indices(directory: Path) -> list[int]:
    matches = (SNAPSHOT_NAME.fullmatch(path.name) for path in directory.glob("*.h5"))
    return sorted(int(match[1]) for match in matches if match)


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
