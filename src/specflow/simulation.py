"""The time integration of a set of equations from an initial state."""

from specflow.logs import duration, logger, table
import math
import sys
import time as clock
from collections.abc import Generator, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import torch

from specflow.equation import Equation
from specflow.graph.plan import Plan
from specflow.graph.state import State
from specflow.integrators import LANDING_TOLERANCE, Integrator
from specflow.mesh import Mesh
from specflow.outputs import (
    NoOutputWriter,
    Output,
    Outputs,
    OutputWriter,
    Restart,
)
from specflow.physics.stochastic import (
    StochasticProcess,
    check_keys,
    stochastic_processes_read_by,
)
from specflow.run_info import run_info_rows
from specflow.snapshots import Snapshot, code_commit


@dataclass(frozen=True)
class _Stop:
    time: float
    due: frozenset[int]


@dataclass(frozen=True)
class _Resumed:
    index: int
    snapshot: Snapshot


@dataclass
class _StartingPoint:
    values: dict[str, torch.Tensor]
    time: float
    step: int
    resumed: _Resumed | None

    def release(self) -> dict[str, torch.Tensor]:
        """Return the values and stop holding them."""
        values, self.values = self.values, {}
        return values


@dataclass
class _Position:
    time: float
    step: int


@dataclass
class _Pace:
    wall_start: float
    step_start: int


class Simulation:
    """Equations advanced by an integrator, which owns its time-step limiters.

    The simulation builds its ``state`` from its equations' variables; the
    requests of its outputs are built on it. A run advances the stochastic
    processes that the integrator's plans and the outputs' plans read.

    A run builds timed plans if ``timed`` is set when it starts, and then logs
    the share of each plan in its wall time, which spans the whole run, the
    building of the plans included; that building counts as outside the plans.
    A run opens its log with a sentence naming its case, the script launched,
    and its commit, followed by the table of its run info if it has outputs,
    and logs its progress every ``log_every`` steps.
    """

    def __init__(
        self,
        mesh: Mesh,
        equations: Sequence[Equation],
        integrator: Integrator,
    ) -> None:
        self.mesh = mesh
        self.equations = tuple(equations)
        self.integrator = integrator
        self.timed = False
        self.log_every = 100
        self.state = State(mesh, self._check_variables())
        self._check_linear_operators()

    @property
    def log_every(self) -> int:
        """Step count between two progress lines."""
        return self._log_every

    @log_every.setter
    def log_every(self, value: int) -> None:
        if value < 1:
            raise ValueError(f"log_every must be positive, got {value}")
        self._log_every = value

    def run(
        self,
        initial: Mapping[str, torch.Tensor],
        end: float,
        outputs: Outputs | None = None,
        start: float = 0.0,
    ) -> dict[str, torch.Tensor]:
        """Integrate from ``start`` to ``end``, holding no given tensor after a step."""
        Simulation._check_end(start, end)
        point = _StartingPoint(self.state.populate(initial, start), start, 0, None)
        del initial
        self._check_values(point.values)
        return self._integrate(point, end, outputs)

    def resume(
        self, index: int, end: float, outputs: Outputs
    ) -> dict[str, torch.Tensor]:
        """Integrate from the restart of a snapshot to ``end``, deleting later ones."""
        snapshot = outputs.snapshot(index, self.mesh)
        Simulation._check_end(snapshot.time, end)
        values = snapshot.values(self.state)
        self._check_values(values)
        point = _StartingPoint(
            values, snapshot.time, snapshot.step, _Resumed(index, snapshot)
        )
        return self._integrate(point, end, outputs)

    def _check_variables(self) -> tuple[str, ...]:
        variables: list[str] = []
        for equation in self.equations:
            if equation.variable in variables:
                raise ValueError(
                    f"variable {equation.variable!r} evolved by more than one equation"
                )
            variables.append(equation.variable)
        return tuple(variables)

    def _check_linear_operators(self) -> None:
        operators = {e.variable: e.linear_operator() for e in self.equations}
        plan = Plan(operators, self.mesh, name="linear operators", one_off=True)
        names = sorted([*plan.arguments, *(capture.name for capture in plan.captures)])
        if names:
            raise ValueError(
                "a linear operator reads only geometry and constants, not "
                f"{', '.join(names)}"
            )

    def _check_values(self, values: Mapping[str, torch.Tensor]) -> None:
        for variable in self.state.variables:
            self._check_tensor(variable, values[variable])

    def _check_tensor(self, key: str, tensor: torch.Tensor) -> None:
        mesh = self.mesh
        scalar = mesh.spectral_shape
        vector = (mesh.dimension, *scalar)
        if tensor.shape not in (scalar, vector):
            raise ValueError(
                f"variable {key!r} has shape {tuple(tensor.shape)}, expected "
                f"{scalar} for a scalar or {vector} for a vector"
            )
        if tensor.dtype != mesh.complex_dtype:
            raise ValueError(
                f"variable {key!r} has dtype {tensor.dtype}, "
                f"expected {mesh.complex_dtype}"
            )
        if tensor.device != mesh.device:
            raise ValueError(
                f"variable {key!r} is on device {tensor.device}, expected {mesh.device}"
            )

    @torch.inference_mode()
    def _integrate(
        self, start: _StartingPoint, end: float, outputs: Outputs | None
    ) -> dict[str, torch.Tensor]:
        integrator = self.integrator
        values = start.release()
        position = _Position(start.time, start.step)
        run_start = clock.perf_counter()
        self._log_start(start.resumed is not None, outputs)
        integrator.setup(self.mesh, self.equations, self.state, timed=self.timed)
        stops, writer = self._open_outputs(start, end, outputs, values)
        try:
            processes = self._start(values, start.resumed, writer)
            pace = _Pace(clock.perf_counter(), position.step)
            for stop in stops:
                values = self._advance(values, stop.time, position, processes, pace)
                writer.write(
                    stop.due,
                    values,
                    {name: values[name] for name in self.state.variables},
                    {process.name: process.saved for process in processes},
                    position.time,
                    position.step,
                    integrator.time_step,
                )
        finally:
            self._log_end(position, start.step, run_start, writer)
        return values

    def _open_outputs(
        self,
        start: _StartingPoint,
        end: float,
        outputs: Outputs | None,
        values: Mapping[str, torch.Tensor],
    ) -> tuple[list[_Stop], OutputWriter]:
        if outputs is None:
            return [_Stop(end, frozenset())], NoOutputWriter()
        resumed = start.resumed is not None
        stops = Simulation._stops(start.time, end, outputs.outputs, resumed)
        due = {stop.due for stop in stops}
        writer = outputs.open(self.mesh, due, values, resumed=resumed, timed=self.timed)
        return stops, writer

    def _start(
        self,
        values: dict[str, torch.Tensor],
        restart: _Resumed | None,
        writer: OutputWriter,
    ) -> tuple[StochasticProcess, ...]:
        """Start or resume the stochastic processes and the integrator."""
        processes = stochastic_processes_read_by(
            self.integrator.captures | writer.captures
        )
        if restart is None:
            for process in processes:
                process.start()
        else:
            check_keys(
                restart.snapshot.stochastic_processes.keys(),
                {process.name for process in processes},
                f"snapshot {restart.index}",
                "stochastic processes",
            )
            restart.snapshot.resume_processes(processes)
        with Simulation._naming_step(restart.snapshot.step if restart else 0):
            self.integrator.start(
                values, None if restart is None else restart.snapshot.time_step
            )
        if restart is not None:
            writer.resume(restart.index, restart.snapshot.time)
        return processes

    def _advance(
        self,
        values: dict[str, torch.Tensor],
        stop_time: float,
        position: _Position,
        processes: Sequence[StochasticProcess],
        pace: _Pace,
    ) -> dict[str, torch.Tensor]:
        integrator = self.integrator
        while position.time < stop_time:
            proposed = integrator.time_step
            if stop_time - position.time <= proposed * (1 + LANDING_TOLERANCE):
                taken, position.time = stop_time - position.time, stop_time
            else:
                taken, position.time = proposed, position.time + proposed
            with Simulation._naming_step(position.step + 1):
                values = integrator.step(values, taken, position.time)
                for process in processes:
                    process.advance(taken)
                integrator.propose_time_step(values)
            position.step += 1
            logger.debug(
                f"step {position.step}, time {position.time:.6g}, time_step {taken:.6g}"
            )
            self._log_pace(position, pace)
        return values

    def _log_pace(self, position: _Position, pace: _Pace) -> None:
        if position.step % self.log_every:
            return
        wall = clock.perf_counter()
        per_step = (wall - pace.wall_start) / (position.step - pace.step_start)
        self._log_progress(position.step, position.time, per_step)
        pace.wall_start, pace.step_start = wall, position.step

    def _log_end(
        self,
        position: _Position,
        first_step: int,
        run_start: float,
        writer: OutputWriter,
    ) -> None:
        wall = clock.perf_counter() - run_start
        lines = [
            f"The run reached t = {position.time:.6g} after "
            f"{position.step - first_step} steps in {duration(wall)}."
        ]
        if self.timed:
            plans = self.integrator.plans + writer.plans
            lines.append(Simulation._timing_table(plans, wall))
        if self.mesh.device.type == "cuda":
            lines.extend(Simulation._cuda_memory(self.mesh.device))
        logger.info("\n".join(lines))

    def _log_start(self, resumed: bool, outputs: Outputs | None) -> None:
        """Log the sentence that opens a run and, with outputs, its run info."""
        case = Path(sys.argv[0]).stem
        commit = code_commit()
        at_commit = f" at commit {commit[:7]}" if commit else ""
        state = "resumed" if resumed else "fresh"
        message = f"Starting a {state} run of {case}{at_commit}."
        if outputs is not None:
            rows = run_info_rows(outputs.run_info, self.mesh)
            message += "\n" + table(("group", "name", "value"), rows)
        logger.info(message)

    def _log_progress(self, step: int, time: float, per_step: float) -> None:
        integrator = self.integrator
        rows = [
            ("Step", f"{step}"),
            ("Time", f"{time:.6g}"),
            (
                "Time step",
                f"{integrator.time_step:.2e}, set by {integrator.proposed_by}",
            ),
            *(
                (name, f"{limit.value:.2f}")
                for name, limit in integrator.limits.items()
            ),
            ("Per step", f"{per_step:.3f} s"),
        ]
        width = max(len(label) for label, _ in rows) + 2
        logger.info(
            "\n".join(f"{label + ':':<{width}}{value}" for label, value in rows)
        )

    @staticmethod
    def _cuda_memory(device: torch.device) -> list[str]:
        """Return the peak memory line of a CUDA device, and log its summary at DEBUG.

        A CUDA error while reading them, such as after a device-side assert, is
        logged as a warning instead of raised, so it never masks the error of a
        failed run.
        """
        try:
            summary = torch.cuda.memory_summary(device)
            peak = torch.cuda.max_memory_allocated(device) / 1e9
        except RuntimeError:
            logger.warning("No CUDA memory report", exc_info=True)
            return []
        logger.debug(summary)
        return [f"Peak memory allocated: {peak:.3f} GB."]

    @staticmethod
    def _timing_table(plans: Sequence[Plan], wall: float) -> str:
        rows = [(plan.name, plan.evaluations, plan.total_time) for plan in plans]
        rows.append(("outside plans", 0, wall - sum(row[2] for row in rows)))
        return table(
            ("plan", "evaluations", "time (s)", "share"),
            [
                (
                    name,
                    str(evaluations) if evaluations else "",
                    f"{seconds:.3f}",
                    f"{100 * seconds / wall if wall > 0 else 0.0:.1f} %",
                )
                for name, evaluations, seconds in rows
            ],
            right=(1, 2, 3),
        )

    @staticmethod
    @contextmanager
    def _naming_step(step: int) -> Generator[None]:
        try:
            yield
        except FloatingPointError as error:
            raise FloatingPointError(f"{error}, step {step}") from error

    @staticmethod
    def _check_end(time: float, end: float) -> None:
        if not end >= time:
            raise ValueError(f"end {end} is before {time:g}")

    @staticmethod
    def _stops(
        time: float, end: float, outputs: Sequence[Output], resumed: bool
    ) -> list[_Stop]:
        intervals = [output.interval for output in outputs]
        positions = range(len(outputs))
        tolerance = LANDING_TOLERANCE * min(intervals, default=math.inf)
        stops = [
            _Stop(output_time, frozenset({position}))
            for position in positions
            for output_time in Simulation._output_times(
                time, end, intervals[position], tolerance
            )
        ]
        stops.sort(key=lambda stop: stop.time)
        merged = [_Stop(time, frozenset() if resumed else frozenset(positions))]
        for stop in stops:
            if stop.time - merged[-1].time <= tolerance:
                last = merged.pop()
                stop = _Stop(last.time, last.due | stop.due)
            merged.append(stop)
        if end > time:
            due = frozenset(
                position
                for position in positions
                if isinstance(outputs[position], Restart)
                or Simulation._is_output_time(end, intervals[position], tolerance)
            )
            merged.append(_Stop(end, due))
        return merged

    @staticmethod
    def _output_times(
        time: float, end: float, interval: float, tolerance: float
    ) -> Iterator[float]:
        index = math.floor(time / interval) + 1
        while index * interval - time <= tolerance:
            index += 1
        while end - index * interval > tolerance:
            yield index * interval
            index += 1

    @staticmethod
    def _is_output_time(time: float, interval: float, tolerance: float) -> bool:
        return abs(round(time / interval) * interval - time) <= tolerance
