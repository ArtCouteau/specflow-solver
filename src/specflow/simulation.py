"""The time integration of a set of equations from an initial state."""

import logging
import math
import time as clock
from collections.abc import Generator, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass

import torch

from specflow.equation import Equation
from specflow.graph.plan import Plan
from specflow.graph.state import State
from specflow.integrators import LANDING_TOLERANCE, Integrator
from specflow.mesh import Mesh
from specflow.outputs import Outputs, OutputWriter, SavedProcesses
from specflow.physics.stochastic import StochasticProcess, check_keys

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
    time_step: float
    saved: SavedProcesses | None


class Simulation:
    """Equations advanced by an integrator, which owns its time-step limiters.

    The simulation builds its ``state`` from its equations' variables; the
    requests of its outputs are built on it.
    """

    def __init__(
        self,
        mesh: Mesh,
        equations: Sequence[Equation],
        integrator: Integrator,
        stochastic_processes: Sequence[StochasticProcess] = (),
    ) -> None:
        self.mesh = mesh
        self.equations = tuple(equations)
        self.integrator = integrator
        self.stochastic_processes = tuple(stochastic_processes)
        self.state = State(mesh, self._check_variables())
        self._check_process_names()
        self._check_linear_operators()

    def run(
        self,
        initial: Mapping[str, torch.Tensor],
        end: float,
        outputs: Outputs | None = None,
    ) -> None:
        """Integrate from the initial variables, at time 0, to ``end``.

        The tensors given are left untouched; ``outputs`` is how a run is seen.
        """
        Simulation._check_end(0.0, end)
        values = self.state.populate(time=0.0, **initial)
        self._check_values(values)
        first_time_step = self.integrator.initial_time_step
        start = _StartingPoint(values, 0.0, 0, first_time_step, None)
        self._integrate(start, end, outputs)

    def resume(self, end: float, outputs: Outputs) -> None:
        """Integrate from the latest snapshot of ``outputs`` to ``end``.

        The variables, the stochastic processes, the step count and the proposed
        time step are restored from that snapshot.
        """
        snapshot = outputs.latest_snapshot(self.mesh)
        Simulation._check_end(snapshot.time, end)
        values = snapshot.values(self.state)
        self._check_values(values)
        self._check_saved(snapshot.stochastic_processes)
        start = _StartingPoint(
            values,
            snapshot.time,
            snapshot.step,
            snapshot.time_step,
            snapshot.stochastic_processes,
        )
        self._integrate(start, end, outputs)

    def _check_variables(self) -> tuple[str, ...]:
        variables: list[str] = []
        for equation in self.equations:
            if equation.variable in variables:
                raise ValueError(
                    f"variable {equation.variable!r} evolved by more than one equation"
                )
            variables.append(equation.variable)
        return tuple(variables)

    def _check_process_names(self) -> None:
        names: set[str] = set()
        for process in self.stochastic_processes:
            if process.name in names:
                raise ValueError(f"stochastic process name {process.name!r} used twice")
            names.add(process.name)
            if process.name in self.state:
                raise ValueError(
                    f"stochastic process {process.name!r} is named like a variable"
                )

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

    def _check_saved(self, saved: SavedProcesses) -> None:
        names = {process.name for process in self.stochastic_processes}
        check_keys(saved.keys(), names, "the latest snapshot", "stochastic processes")

    def _saved(self) -> dict[str, Mapping[str, torch.Tensor]]:
        return {process.name: process.saved for process in self.stochastic_processes}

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
    ) -> None:
        integrator = self.integrator
        resumed = start.saved is not None
        for process in self.stochastic_processes:
            if start.saved is None:
                process.start()
            else:
                process.resume(start.saved[process.name])
        values = start.values
        time, step = start.time, start.step
        integrator.setup(self.mesh, self.equations, self.state, start.time_step)
        owned = {
            *(p.capture for p in self.stochastic_processes),
            integrator.time_step_taken,
            integrator.proposed_time_step,
        }
        foreign = sorted(capture.name for capture in integrator.captures - owned)
        if foreign:
            raise ValueError(
                "the integrator's plans read captures the run does not own: "
                f"{', '.join(foreign)}"
            )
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
            writer = outputs.open(self.mesh, due, values, resumed)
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
                    for process in self.stochastic_processes:
                        process.advance(taken)
                    integrator.propose_time_step(values)
                step += 1
                logger.debug(f"step {step}, time {time:.6g}, time_step {taken:.6g}")
            if writer is not None and stop.samples:
                writer.sample(stop.samples, values, time, step)
            if writer is not None and stop.snapshot:
                proposed = integrator.time_step
                variables = {name: values[name] for name in self.state.variables}
                writer.write(variables, self._saved(), time, step, proposed)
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
