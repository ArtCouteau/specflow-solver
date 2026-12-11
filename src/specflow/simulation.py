"""The time integration of a set of equations from an initial state."""

import logging
import math
import time as clock
from collections.abc import Generator, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass

import torch

from specflow.equation import Equation
from specflow.graph.plan import Plan, PlanOptions
from specflow.graph.state import State
from specflow.integrators import LANDING_TOLERANCE, Integrator
from specflow.mesh import Mesh
from specflow.outputs import Outputs, OutputWriter
from specflow.physics.stochastic import check_keys, stochastic_processes_read_by
from specflow.snapshots import Snapshot

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class _Stop:
    time: float
    snapshot: bool
    samples: frozenset[str]


@dataclass(frozen=True)
class _StartingPoint:
    values: dict[str, torch.Tensor]
    time: float
    step: int
    snapshot: Snapshot | None


class Simulation:
    """Equations advanced by an integrator, which owns its time-step limiters.

    The simulation builds its ``state`` from its equations' variables; the
    requests of its outputs are built on it. A run advances the stochastic
    processes that the integrator's plans and the outputs' plans read.

    A run builds timed plans if ``timed`` is set when it starts, and then logs
    the share of each plan in its wall time, which spans the whole run, the
    building of the plans included; that building counts as outside the plans.

    A run compiles its plans if ``compile`` is set when it starts, and also splits
    their complex tensors into real pairs if ``compile_complex`` is set, which needs
    ``compile``. Each plan compiles at its first evaluation, which a timed run
    counts in the plan's time.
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
        self.compile = False
        self.compile_complex = False
        self.state = State(mesh, self._check_variables())
        self._check_linear_operators()

    @torch.inference_mode()
    def run(
        self,
        initial: Mapping[str, torch.Tensor],
        end: float,
        outputs: Outputs | None = None,
    ) -> dict[str, torch.Tensor]:
        """Integrate from the initial variables, at time 0, to ``end``.

        The tensors given are left untouched. Return the values at ``end``.
        """
        Simulation._check_end(0.0, end)
        values = self.state.populate(initial, 0.0)
        self._check_values(values)
        return self._integrate(_StartingPoint(values, 0.0, 0, None), end, outputs)

    @torch.inference_mode()
    def resume(self, end: float, outputs: Outputs) -> dict[str, torch.Tensor]:
        """Integrate from the latest snapshot of ``outputs`` to ``end``.

        The variables, the stochastic processes and the step count are restored
        from that snapshot, and so is the proposed time step if the integrator
        has limiters. Return the values at ``end``.
        """
        snapshot = outputs.latest_snapshot(self.mesh)
        Simulation._check_end(snapshot.time, end)
        values = snapshot.values(self.state)
        self._check_values(values)
        start = _StartingPoint(values, snapshot.time, snapshot.step, snapshot)
        return self._integrate(start, end, outputs)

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
        plan = Plan(
            operators, self.mesh, name="linear operators", log_level=logging.DEBUG
        )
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

    def _integrate(
        self, start: _StartingPoint, end: float, outputs: Outputs | None
    ) -> dict[str, torch.Tensor]:
        integrator = self.integrator
        snapshot = start.snapshot
        resumed = snapshot is not None
        values = start.values
        time, step = start.time, start.step
        run_start = clock.perf_counter()
        options = PlanOptions(self.timed, self.compile, self.compile_complex)
        integrator.setup(self.mesh, self.equations, self.state, options=options)
        writer: OutputWriter | None = None
        stops = [_Stop(end, False, frozenset())]
        if outputs is not None:
            intervals = {
                name: series.interval for name, series in outputs.time_series.items()
            }
            stops = Simulation._stops(
                time, end, outputs.snapshot_interval, intervals, resumed
            )
            due = {stop.samples for stop in stops}
            writer = outputs.open(self.mesh, due, values, resumed, options=options)
        try:
            captures = integrator.captures
            if writer is not None:
                captures |= writer.captures
            processes = stochastic_processes_read_by(captures)
            if snapshot is None:
                for process in processes:
                    process.start()
            else:
                check_keys(
                    snapshot.stochastic_processes.keys(),
                    {process.name for process in processes},
                    "the latest snapshot",
                    "stochastic processes",
                )
                snapshot.resume_processes(processes)
                if writer is not None:
                    writer.resume(values)
            with Simulation._naming_step(step):
                integrator.start(
                    values, None if snapshot is None else snapshot.time_step
                )
            wall_start, step_start = clock.perf_counter(), step
            for stop in stops:
                while time < stop.time:
                    proposed = integrator.time_step
                    if stop.time - time <= proposed * (1 + LANDING_TOLERANCE):
                        taken, time = stop.time - time, stop.time
                    else:
                        taken, time = proposed, time + proposed
                    with Simulation._naming_step(step + 1):
                        values = integrator.step(values, taken, time)
                        for process in processes:
                            process.advance(taken)
                        integrator.propose_time_step(values)
                    step += 1
                    logger.debug(f"step {step}, time {time:.6g}, time_step {taken:.6g}")
                if writer is not None and stop.samples:
                    writer.sample(stop.samples, values, time, step)
                if writer is not None and stop.snapshot:
                    proposed = integrator.time_step
                    variables = {name: values[name] for name in self.state.variables}
                    saved = {process.name: process.saved for process in processes}
                    writer.write(variables, saved, time, step, proposed)
                    wall = clock.perf_counter()
                    limits = "".join(
                        f"{name} {limit.value:.3g}, "
                        for name, limit in integrator.limits.items()
                    )
                    per_step = (wall - wall_start) / max(step - step_start, 1)
                    logger.info(
                        f"step {step}, time {time:.6g}, time_step {proposed:.6g} "
                        f"set by {integrator.proposed_by}, {limits}"
                        f"{per_step:.3g} s per step"
                    )
                    wall_start, step_start = wall, step
        finally:
            if self.timed:
                plans = integrator.plans
                if writer is not None:
                    plans += writer.plans
                wall = clock.perf_counter() - run_start
                logger.info(Simulation._timing_table(plans, wall))
            if self.mesh.device.type == "cuda":
                Simulation._log_cuda_memory(self.mesh.device)
        return values

    @staticmethod
    def _log_cuda_memory(device: torch.device) -> None:
        """Log the memory summary and peak of a CUDA device.

        A CUDA error while reading them, such as after a device-side assert, is
        logged as a warning instead of raised, so it never masks the error of a
        failed run.
        """
        try:
            summary = torch.cuda.memory_summary(device)
            peak = torch.cuda.max_memory_allocated(device) / 1e9
        except RuntimeError:
            logger.warning("no CUDA memory report", exc_info=True)
            return
        logger.info(summary)
        logger.info(f"peak memory allocated {peak:.3f} GB")

    @staticmethod
    def _timing_table(plans: Sequence[Plan], wall: float) -> str:
        rows = [(plan.name, plan.evaluations, plan.total_time) for plan in plans]
        rows.append(("outside plans", 0, wall - sum(row[2] for row in rows)))
        lines = ["timing of the plans: name | evaluations | time | share of wall time"]
        lines += [
            f"{name} | {evaluations} | {seconds:.6f} s | "
            f"{100 * seconds / wall if wall > 0 else 0.0:.2f} %"
            for name, evaluations, seconds in rows
        ]
        lines.append(f"wall time {wall:.6f} s")
        return "\n".join(lines)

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
        time: float,
        end: float,
        snapshot_interval: float,
        intervals: Mapping[str, float],
        resumed: bool,
    ) -> list[_Stop]:
        tolerance = LANDING_TOLERANCE * min([snapshot_interval, *intervals.values()])
        stops = [
            _Stop(output_time, True, frozenset())
            for output_time in Simulation._output_times(
                time, end, snapshot_interval, tolerance
            )
        ]
        for name, interval in intervals.items():
            stops += [
                _Stop(output_time, False, frozenset({name}))
                for output_time in Simulation._output_times(
                    time, end, interval, tolerance
                )
            ]
        stops.sort(key=lambda stop: stop.time)
        merged: list[_Stop] = []
        if not resumed:
            merged.append(_Stop(time, True, frozenset(intervals)))
        for stop in stops:
            if merged and stop.time - merged[-1].time <= tolerance:
                last = merged.pop()
                stop = _Stop(
                    last.time,
                    last.snapshot or stop.snapshot,
                    last.samples | stop.samples,
                )
            merged.append(stop)
        if end > time:
            samples = frozenset(
                name
                for name, interval in intervals.items()
                if Simulation._is_output_time(end, interval, tolerance)
            )
            merged.append(_Stop(end, True, samples))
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
