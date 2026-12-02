"""Snapshots and the diagnostics time series of a simulation, in one directory.

Snapshots are named by a zero-padded index, ``snapshot_000000.h5``, and hold the
metadata as attributes: ``time``, ``step``, ``time_step`` (the time step proposed from
the snapshot's state), ``points``, ``length``, ``dimension``, ``dtype`` and ``commit``
(empty unless the package is the ``src/specflow`` of a git checkout). Every snapshot,
or only the snapshot at the end of each run, holds the spectral state, each variable
under ``state/<equation>/<variable>`` with the name of the equation evolving it, and
what each stochastic process saved under ``stochastic_processes/<name>/<key>``; a
resumed run starts from the latest snapshot holding them and numbers its snapshots
after the last one. A snapshot also holds each sampled diagnostic and each diagnostic
expression of the catalogue, evaluated at its sample time, under
``diagnostics/<name>``, with the constants of an expression as attributes, and, when
there are sampled diagnostics or an expression uses a profile, the shell centres and
mode counts under ``shells/wavenumbers`` and ``shells/counts``. The time series,
``time_series.h5``, created at the first output time, holds one resizable dataset each
for ``time``, ``step`` and every diagnostic, with one row per evaluation up to the
latest snapshot's step, unless the outputs hold diagnostic expressions and no
time-series diagnostic: each output time appends its rows before writing its snapshot,
so that a run failing in between leaves rows past the latest snapshot, which resume
refuses. After a run, ``Outputs.evaluate`` adds new diagnostic expressions to the
snapshots holding the state. Fields go through the decomposition's gather and scatter,
while stochastic processes, replicated on every rank, are written as they are and
loaded whole. Only rank 0 writes, and nothing stored is ever deleted or overwritten.
"""

import logging
import math
import re
import subprocess
from collections.abc import Callable, Iterable, Mapping, Sequence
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

type Diagnostic = Callable[[State, float], torch.Tensor]
type SavedProcesses = Mapping[str, Mapping[str, torch.Tensor]]
type StatePlacement = Literal["final", "every"]

SNAPSHOT_PREFIX = "snapshot_"
SNAPSHOT_NAME = re.compile(rf"{SNAPSHOT_PREFIX}([0-9]+)\.h5")
TIME_SERIES_NAME = "time_series.h5"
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
        diagnostics: Functions of (state, time), by name, written to the time series.
        diagnostics_interval: The number of steps between diagnostic evaluations,
            which happen on the steps that are multiples of it.
        sampled: Functions of (state, time), by name, evaluated at each sample
            time, which is each output time, and written into its snapshot. Their
            names are disjoint from those of ``diagnostics``, and no name of
            either holds a ``/``.
        expressions: Mappings from names to diagnostic expressions of the catalogue,
            each computed at each output time and written into its snapshot. Their
            names are unique across the mappings and disjoint from those of
            ``diagnostics`` and ``sampled``.
        state: Where the state and the stochastic processes go: into the snapshot
            at the end of each run only (``"final"``) or into every snapshot
            (``"every"``).
    """

    def __init__(
        self,
        path: Path | str,
        snapshot_interval: float,
        diagnostics: Mapping[str, Diagnostic] | None = None,
        diagnostics_interval: int = 1,
        sampled: Mapping[str, Diagnostic] | None = None,
        expressions: Iterable[Mapping[str, catalogue.Diagnostic]] = (),
        state: StatePlacement = "final",
    ) -> None:
        if not (math.isfinite(snapshot_interval) and snapshot_interval > 0):
            raise ValueError(
                f"snapshot interval must be positive and finite, "
                f"got {snapshot_interval}"
            )
        if diagnostics_interval < 1:
            raise ValueError(
                f"diagnostics interval must be at least 1, got {diagnostics_interval}"
            )
        self.path = Path(path)
        self.snapshot_interval = snapshot_interval
        self.diagnostics = dict(diagnostics or {})
        self.diagnostics_interval = diagnostics_interval
        self.sampled = dict(sampled or {})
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
        for name in RESERVED_NAMES:
            if name in self.diagnostics:
                raise ValueError(f"diagnostic name {name!r} is reserved")
            if name in self.sampled:
                raise ValueError(f"sampled diagnostic name {name!r} is reserved")
        _check_names(self.expressions)
        for name in self.expressions.keys() & (
            self.diagnostics.keys() | self.sampled.keys()
        ):
            raise ValueError(
                f"diagnostic name {name!r} is also a time-series or sampled diagnostic"
            )
        for name in (*self.diagnostics, *self.sampled):
            if "/" in name:
                raise ValueError(f"diagnostic name {name!r} holds a '/'")
        shared = sorted(self.sampled.keys() & self.diagnostics.keys())
        if shared:
            raise ValueError(
                f"sampled diagnostic names {shared} are also in the time series"
            )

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
                _write_diagnostics(snapshot, evaluated, expressions, constants)
                if plan.uses_shells and "shells" not in snapshot:
                    _write_shells(snapshot, shells)

    def open(
        self,
        mesh: Mesh,
        equations: Sequence[Equation],
        resumed: bool = False,
    ) -> "OutputWriter":
        """Return the writer of a run, checking the directory and resolving the plan.

        A fresh run refuses a directory that holds snapshots or a time series; a
        resumed run continues the latest snapshot holding the state, numbering its
        snapshots after the last one and skipping the evaluation steps that the
        time series already holds. The plan of the diagnostic expressions is logged.

        Raises:
            ValueError: A diagnostic expression reads a variable or a contribution
                that the equations cannot provide.
        """
        return OutputWriter(self, mesh, equations, resumed)


class OutputWriter:
    """The outputs of one run: snapshot numbering and buffered diagnostics.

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
        self._time_series = outputs.path / TIME_SERIES_NAME
        self._series = bool(outputs.diagnostics) or not outputs.expressions
        self._times: list[float] = []
        self._steps: list[int] = []
        self._buffers: dict[str, list[torch.Tensor]] = {
            name: [] for name in outputs.diagnostics
        }
        self.resumed = resumed
        self._stored_step = -1
        if resumed:
            self._index = self._check_resume()
        else:
            self._index = 0
            self._check_fresh()
        self._shells = Shells(mesh)
        self._writes_shells = bool(outputs.sampled) or self._plan.uses_shells

    def sample(self, state: State, time: float, step: int) -> None:
        """Buffer copies of the diagnostics on device on an evaluation step."""
        if step % self._outputs.diagnostics_interval or step <= self._stored_step:
            return
        self._times.append(time)
        self._steps.append(step)
        for name, diagnostic in self._outputs.diagnostics.items():
            self._buffers[name].append(diagnostic(state, time).clone())

    def write(
        self,
        state: State,
        stochastic_processes: SavedProcesses,
        time: float,
        step: int,
        time_step: float,
        final: bool,
    ) -> None:
        """Append the buffered diagnostics, then write the snapshot of an output time.

        ``stochastic_processes`` holds what each stochastic process saved, by name,
        written with the state into every snapshot or only into the ``final`` one of
        the run. The output time is a sample time, at which the sampled diagnostics
        are evaluated.

        Raises:
            FloatingPointError: A buffered or a sampled diagnostic is not finite;
                nothing is written.
        """
        columns = self._columns()
        sampled = self._sampled(state, time, step)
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
            self._append_rows(columns)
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
                for name, tensor in sampled.items():
                    snapshot.create_dataset(f"diagnostics/{name}", data=tensor.numpy())
                _write_diagnostics(
                    snapshot,
                    evaluated,
                    self._outputs.expressions,
                    self._outputs.constants,
                )
                if self._writes_shells:
                    _write_shells(snapshot, self._shells)
        self._index += 1
        self._times.clear()
        self._steps.clear()
        for buffer in self._buffers.values():
            buffer.clear()

    def _check_fresh(self) -> None:
        path = self._outputs.path
        if _snapshot_indices(path):
            raise FileExistsError(
                f"{path} already holds snapshots; resume or choose another directory"
            )
        if self._time_series.exists():
            raise FileExistsError(
                f"{path} already holds a time series; resume or choose another "
                f"directory"
            )

    def _check_resume(self) -> int:
        with h5py.File(_latest_snapshot_path(self._outputs.path), "r") as snapshot:
            latest_step = int(_number(snapshot.attrs, "step"))
        with h5py.File(_latest_state_path(self._outputs.path), "r") as snapshot:
            group = snapshot.get("diagnostics")
            sampled = set(group) if isinstance(group, h5py.Group) else set[str]()
        stored, steps = set[str](), torch.zeros(0)
        if self._series:
            with h5py.File(self._time_series, "r") as series:
                stored = set(series) - set(RESERVED_NAMES)
                if "step" in series:
                    steps = _read(series, "step")
        if steps.numel() and steps.max().item() > latest_step:
            raise ValueError(
                f"the time series holds rows up to step {int(steps.max().item())}, "
                f"past the latest snapshot's step {latest_step}"
            )
        if steps.numel():
            self._stored_step = int(steps.max().item())
        if stored != set(self._outputs.diagnostics):
            raise ValueError(
                f"the time series holds the diagnostics {sorted(stored)}, "
                f"expected {sorted(self._outputs.diagnostics)}"
            )
        expected = set(self._outputs.sampled) | set(self._outputs.expressions)
        if sampled != expected:
            raise ValueError(
                f"the latest snapshot holds the sampled diagnostics "
                f"{sorted(sampled)}, expected {sorted(expected)}"
            )
        return _snapshot_indices(self._outputs.path)[-1] + 1

    def _columns(self) -> dict[str, torch.Tensor]:
        if not self._steps:
            return {}
        columns = {
            name: torch.stack(buffer).cpu() for name, buffer in self._buffers.items()
        }
        self._check_finite(columns)
        return columns

    def _sampled(self, state: State, time: float, step: int) -> dict[str, torch.Tensor]:
        sampled: dict[str, torch.Tensor] = {}
        for name, diagnostic in self._outputs.sampled.items():
            value = diagnostic(state, time).cpu()
            if not torch.isfinite(value).all():
                raise FloatingPointError(
                    f"sampled diagnostic {name!r} is not finite at step {step}, "
                    f"time {time:.6g}"
                )
            sampled[name] = value
        return sampled

    def _evaluated(
        self, state: State, time: float, step: int
    ) -> dict[str, torch.Tensor]:
        context = catalogue.Context(
            self._mesh, self._shells, state, time, self._equation_list
        )
        return _evaluate(self._plan, context, step)

    def _append_rows(self, columns: Mapping[str, torch.Tensor]) -> None:
        if not (self._series and self._steps):
            return
        with h5py.File(self._time_series, "a") as series:
            _append(series, "time", torch.tensor(self._times, dtype=torch.float64))
            _append(series, "step", torch.tensor(self._steps, dtype=torch.int64))
            for name, column in columns.items():
                _append(series, name, column)

    def _check_finite(self, columns: Mapping[str, torch.Tensor]) -> None:
        for row in range(len(self._steps)):
            for name, column in columns.items():
                if not torch.isfinite(column[row]).all():
                    raise FloatingPointError(
                        f"diagnostic {name!r} is not finite at step "
                        f"{self._steps[row]}, time {self._times[row]:.6g}"
                    )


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
) -> None:
    for name, tensor in evaluated.items():
        dataset = snapshot.create_dataset(f"diagnostics/{name}", data=tensor.numpy())
        dataset.attrs.update(constants[name])
        dataset.attrs.update(expressions[name].attributes)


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


def _append(series: h5py.File, name: str, column: torch.Tensor) -> None:
    if name not in series:
        series.create_dataset(
            name, data=column.numpy(), maxshape=(None, *column.shape[1:]), chunks=True
        )
        return
    dataset = series[name]
    if not isinstance(dataset, h5py.Dataset):
        raise ValueError(f"time series entry {name!r} is not a dataset")
    rows = dataset.shape[0]
    dataset.resize(rows + column.shape[0], axis=0)
    dataset[rows:] = column.numpy()


def _read(series: h5py.File, name: str) -> torch.Tensor:
    dataset = series[name]
    if not isinstance(dataset, h5py.Dataset):
        raise ValueError(f"time series entry {name!r} is not a dataset")
    return torch.from_numpy(dataset[()])


def _number(attrs: h5py.AttributeManager, name: str) -> float:
    return float(torch.as_tensor(attrs[name]).item())


def _dtype_name(mesh: Mesh) -> str:
    return str(mesh.dtype).removeprefix("torch.")


def _snapshot_path(directory: Path, index: int) -> Path:
    return directory / f"{SNAPSHOT_PREFIX}{index:06d}.h5"


def _latest_snapshot_path(directory: Path) -> Path:
    paths = snapshot_paths(directory)
    if not paths:
        raise FileNotFoundError(f"{directory} holds no snapshot to resume from")
    return paths[-1]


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
