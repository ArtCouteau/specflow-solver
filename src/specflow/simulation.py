"""The time integration of a set of equations from an initial state."""

import logging
import math
import time as clock
from collections.abc import Generator, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass

import torch

from specflow.equation import Equation
from specflow.graph.inputs import TIME, TIME_STEP, bind
from specflow.graph.plan import Plan
from specflow.graph.state import State
from specflow.integrators import LANDING_TOLERANCE, Integrator
from specflow.mesh import Mesh
from specflow.outputs import Outputs, OutputWriter, SavedProcesses
from specflow.physics.stochastic import StochasticProcess, check_keys

SCALAR_INPUTS = (TIME, TIME_STEP)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class _Stop:
    time: float
    snapshot: bool
    samples: frozenset[str]


@dataclass(frozen=True)
class _StartingPoint:
    state: State
    time: float
    step: int
    time_step: float | None
    saved: SavedProcesses | None


class Simulation:
    """Equations advanced by an integrator, which owns its time-step controller."""

    def __init__(
        self,
        mesh: Mesh,
        equations: Sequence[Equation],
        integrator: Integrator,
        outputs: Outputs | None = None,
        stochastic_processes: Sequence[StochasticProcess] = (),
    ) -> None:
        self.mesh = mesh
        self.equations = tuple(equations)
        self.integrator = integrator
        self.outputs = outputs
        self.stochastic_processes = tuple(stochastic_processes)
        self._variables = self._check_variables()
        self._check_input_names()
        self._check_linear_operators()

    def run(
        self, state: State | Mapping[str, torch.Tensor], end: float
    ) -> dict[str, torch.Tensor]:
        """Evolve ``state`` from time 0 to ``end``, in place, and return its tensors.

        A mapping of tensors is cloned into a state, so that it is left unchanged.
        """
        if not isinstance(state, State):
            clones = {name: tensor.clone() for name, tensor in state.items()}
            state = State(self.mesh, clones)
        _check_end(0.0, end)
        self._check_state(state)
        self._check_time(state, 0.0)
        return self._integrate(_StartingPoint(state, 0.0, 0, None, None), end)

    def resume(self, state: State, end: float) -> dict[str, torch.Tensor]:
        """Evolve the state read from the latest snapshot to ``end``, in place.

        The stochastic processes, the step count and the proposed time step are
        restored from that snapshot, whose time must be the state's.
        """
        outputs = self.outputs
        if outputs is None:
            raise ValueError("a simulation without outputs has nothing to resume")
        snapshot = outputs.latest_snapshot(self.mesh)
        _check_end(snapshot.time, end)
        self._check_state(state)
        self._check_time(state, snapshot.time)
        self._check_saved(snapshot.stochastic_processes)
        start = _StartingPoint(
            state,
            snapshot.time,
            snapshot.step,
            snapshot.time_step,
            snapshot.stochastic_processes,
        )
        return self._integrate(start, end)

    def _check_variables(self) -> tuple[str, ...]:
        variables: list[str] = []
        for equation in self.equations:
            if equation.variable in variables:
                raise ValueError(
                    f"variable {equation.variable!r} evolved by more than one equation"
                )
            variables.append(equation.variable)
        return tuple(variables)

    def _check_input_names(self) -> None:
        for variable in self._variables:
            if variable in SCALAR_INPUTS:
                raise ValueError(f"variable name {variable!r} is reserved")
        names: set[str] = set()
        for process in self.stochastic_processes:
            if process.name in names:
                raise ValueError(f"stochastic process name {process.name!r} used twice")
            names.add(process.name)
            if process.name in SCALAR_INPUTS:
                raise ValueError(
                    f"stochastic process name {process.name!r} is reserved"
                )
            if process.name in self._variables:
                raise ValueError(
                    f"stochastic process {process.name!r} is named like a variable"
                )

    def _check_linear_operators(self) -> None:
        operators = {e.variable: e.linear_operator() for e in self.equations}
        plan = Plan(
            operators, self.mesh, name="linear operators", log_level=logging.DEBUG
        )
        if plan.input_names:
            raise ValueError(
                "a linear operator reads the inputs "
                f"{', '.join(sorted(plan.input_names))}"
            )

    def _inputs(
        self, state: Mapping[str, torch.Tensor], time: float, time_step: float
    ) -> dict[str, torch.Tensor]:
        values = {process.name: process.values for process in self.stochastic_processes}
        return bind(self.mesh, state, time, time_step, values)

    def _check_saved(self, saved: SavedProcesses) -> None:
        names = {process.name for process in self.stochastic_processes}
        check_keys(saved.keys(), names, "the latest snapshot", "stochastic processes")

    def _saved(self) -> dict[str, Mapping[str, torch.Tensor]]:
        return {process.name: process.saved for process in self.stochastic_processes}

    def _check_state(self, state: State) -> None:
        for variable in self._variables:
            if variable not in state:
                raise ValueError(f"state is missing the variable {variable!r}")
        for key, leaf in state.items():
            if key not in self._variables:
                raise ValueError(f"state key {key!r} is evolved by no equation")
            self._check_tensor(key, leaf.tensor)

    def _check_time(self, state: State, time: float) -> None:
        expected = torch.tensor(time, dtype=self.mesh.dtype, device=self.mesh.device)
        if not torch.equal(state.time.tensor, expected):
            raise ValueError(
                f"state is at time {state.time.tensor.item():.6g}, expected {time:.6g}"
            )

    def _check_tensor(self, key: str, tensor: torch.Tensor) -> None:
        mesh = self.mesh
        scalar = mesh.spectral_shape
        vector = (mesh.dimension, *scalar)
        if tensor.shape not in (scalar, vector):
            raise ValueError(
                f"state key {key!r} has shape {tuple(tensor.shape)}, expected "
                f"{scalar} for a scalar or {vector} for a vector"
            )
        if tensor.dtype != mesh.complex_dtype:
            raise ValueError(
                f"state key {key!r} has dtype {tensor.dtype}, "
                f"expected {mesh.complex_dtype}"
            )
        if tensor.device != mesh.device:
            raise ValueError(
                f"state key {key!r} is on device {tensor.device}, "
                f"expected {mesh.device}"
            )

    @torch.inference_mode()
    def _integrate(self, start: _StartingPoint, end: float) -> dict[str, torch.Tensor]:
        integrator = self.integrator
        outputs = self.outputs
        resumed = start.saved is not None
        for process in self.stochastic_processes:
            if start.saved is None:
                process.start()
            else:
                process.resume(start.saved[process.name])
        state = start.state
        time, step = start.time, start.step
        with _naming_step(step):
            integrator.setup(
                self.mesh, self.equations, state, time, self._inputs, start.time_step
            )
        inputs = self._inputs(state.tensors, time, integrator.time_step)
        missing = sorted(integrator.input_names - inputs.keys())
        if missing:
            raise ValueError(
                "the step plan reads inputs the run does not bind: "
                f"{', '.join(missing)}"
            )
        owned = {
            *self.mesh.leaves,
            *(p.leaf for p in self.stochastic_processes),
            *state.values(),
            state.time,
            integrator.time_step_taken,
            integrator.proposed_time_step,
        }
        foreign = sorted(leaf.name for leaf in integrator.leaves - owned)
        if foreign:
            raise ValueError(
                f"the step plan reads leaves the run does not own: {', '.join(foreign)}"
            )
        writer: OutputWriter | None = None
        stops = [_Stop(end, False, frozenset())]
        if outputs is not None:
            intervals = {
                name: series.interval for name, series in outputs.time_series.items()
            }
            stops = _stops(time, end, outputs.snapshot_interval, intervals, resumed)
            due = {stop.samples for stop in stops}
            writer = outputs.open(self.mesh, inputs, due, resumed)
        wall_start, step_start = clock.perf_counter(), step
        for stop in stops:
            while time < stop.time:
                with _naming_step(step + 1):
                    taken, time = integrator.step(time, stop.time)
                for process in self.stochastic_processes:
                    process.advance(taken)
                step += 1
                logger.debug(f"step {step}, time {time:.6g}, time_step {taken:.6g}")
            if writer is not None and stop.samples:
                inputs = self._inputs(state.tensors, time, integrator.time_step)
                writer.sample(stop.samples, inputs, time, step)
            if writer is not None and stop.snapshot:
                proposed = integrator.time_step
                writer.write(state.tensors, self._saved(), time, step, proposed)
                wall = clock.perf_counter()
                cfl_number = integrator.cfl_number
                cfl = "" if cfl_number is None else f"CFL {cfl_number:.3g}, "
                per_step = (wall - wall_start) / max(step - step_start, 1)
                logger.info(
                    f"step {step}, time {time:.6g}, time_step {proposed:.6g}, "
                    f"{cfl}{per_step:.3g} s per step"
                )
                wall_start, step_start = wall, step
        return state.tensors


@contextmanager
def _naming_step(step: int) -> Generator[None]:
    try:
        yield
    except FloatingPointError as error:
        raise FloatingPointError(f"{error}, step {step}") from error


def _check_end(time: float, end: float) -> None:
    if not end >= time:
        raise ValueError(f"end {end} is before {time:g}")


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
        for output_time in _output_times(time, end, snapshot_interval, tolerance)
    ]
    for name, interval in intervals.items():
        stops += [
            _Stop(output_time, False, frozenset({name}))
            for output_time in _output_times(time, end, interval, tolerance)
        ]
    stops.sort(key=lambda stop: stop.time)
    merged: list[_Stop] = []
    if not resumed:
        merged.append(_Stop(time, True, frozenset(intervals)))
    for stop in stops:
        if merged and stop.time - merged[-1].time <= tolerance:
            last = merged.pop()
            stop = _Stop(
                last.time, last.snapshot or stop.snapshot, last.samples | stop.samples
            )
        merged.append(stop)
    if end > time:
        samples = frozenset(
            name
            for name, interval in intervals.items()
            if _is_output_time(end, interval, tolerance)
        )
        merged.append(_Stop(end, True, samples))
    return merged


def _output_times(
    time: float, end: float, interval: float, tolerance: float
) -> Iterator[float]:
    index = math.floor(time / interval) + 1
    while index * interval - time <= tolerance:
        index += 1
    while end - index * interval > tolerance:
        yield index * interval
        index += 1


def _is_output_time(time: float, interval: float, tolerance: float) -> bool:
    return abs(round(time / interval) * interval - time) <= tolerance
