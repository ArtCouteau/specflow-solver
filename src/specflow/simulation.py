"""The time integration of a set of equations from an initial state."""

import logging
import math
import time as clock
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass

import torch

from specflow.equation import Equation, merge_reads, unique_processes
from specflow.graph.inputs import State
from specflow.integrators import LANDING_TOLERANCE, Integrator
from specflow.mesh import Mesh
from specflow.outputs import Outputs, OutputWriter, SavedProcesses
from specflow.physics.stochastic import StochasticProcess

SCALAR_INPUTS = ("time", "time_step")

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
    """Equations advanced by an integrator, which owns its time-step controller.

    ``run`` starts fresh at time 0 from a given initial state and ``resume`` continues
    the latest snapshot of the outputs. With outputs, the stops are the output times of
    the snapshots and of every time series, each an index times its interval from time
    0, those within the landing tolerance of the smallest interval merged into one, and
    the end of each run; the integrator lands on them exactly, so that a resumed run
    lands on the times of the uninterrupted one. A snapshot is written at each of its
    output times and at the end, and stores the time step the integrator proposed from
    its state; the online pass evaluates each time series at its own output times only,
    the end included only when it is one. Each stochastic process the terms read is
    advanced once after every step, and every snapshot stores it. A fresh run with
    outputs writes a snapshot and evaluates every time series at time 0; a resumed run
    does neither at its starting time.

    The run binds the inputs of every plan by name, anew at each evaluation: each
    variable, ``time`` and ``time_step`` as 0-D tensors on the mesh's device and in its
    dtype, and the values of each stochastic process. ``time_step`` is the time step
    taken in the integrator's step plan, the previous proposal in its bounds plan,
    which precedes each proposal, NaN before the first, and the integrator's proposed
    time step in every other plan.

    Raises:
        ValueError: Two equations share a name or a variable, a term reads a key no
            equation evolves, two stochastic processes share a name, a variable or
            a stochastic process is named ``time`` or ``time_step``, or a
            stochastic process is named like a variable.
    """

    def __init__(
        self,
        mesh: Mesh,
        equations: Sequence[Equation],
        integrator: Integrator,
        outputs: Outputs | None = None,
    ) -> None:
        self.mesh = mesh
        self.equations = tuple(equations)
        self.integrator = integrator
        self.outputs = outputs
        self._components = self._check_consistency()
        self._processes = self._collect_processes()
        self._check_input_names()

    def run(self, initial_state: State, end: float) -> dict[str, torch.Tensor]:
        """Return the state at ``end``, integrated from ``initial_state`` at time 0.

        The run starts fresh: at step 0, with the controller's initial time step and
        every stochastic process started, and its outputs refuse a directory that holds
        snapshots. The tensors of ``initial_state`` are copied once and never modified;
        the run executes under inference mode, so the returned tensors are inference
        tensors.

        Raises:
            ValueError: ``end`` is before 0, the initial state does not match the
                equations and the mesh, or a request of the outputs reads an input
                the run does not bind.
        """
        _check_end(0.0, end)
        self._check_state(initial_state)
        return self._integrate(_StartingPoint(initial_state, 0.0, 0, None, None), end)

    def resume(self, end: float) -> dict[str, torch.Tensor]:
        """Return the state at ``end``, continuing the latest snapshot of the outputs.

        The run starts from the snapshot's state, time, step, proposed time step and
        stochastic processes, and executes under inference mode, so the returned
        tensors are inference tensors.

        Raises:
            ValueError: The simulation has no outputs, ``end`` is before the
                snapshot's time, a variable is stored under another equation's name,
                a stochastic process is missing from the snapshot, the snapshot
                holds a stochastic process that no term reads, a request of the
                outputs reads an input the run does not bind, or a time series has
                another interval or holds other requests or rows of other shapes.
            FileNotFoundError: The output directory holds no snapshot.
        """
        outputs = self.outputs
        if outputs is None:
            raise ValueError("a simulation without outputs has nothing to resume")
        snapshot = outputs.latest_snapshot(self.mesh)
        _check_end(snapshot.time, end)
        self._check_state(snapshot.state)
        self._check_equations(snapshot.equations)
        self._check_saved(snapshot.stochastic_processes)
        start = _StartingPoint(
            snapshot.state,
            snapshot.time,
            snapshot.step,
            snapshot.time_step,
            snapshot.stochastic_processes,
        )
        return self._integrate(start, end)

    def _check_consistency(self) -> dict[str, tuple[int, ...] | None]:
        names: set[str] = set()
        variables: list[str] = []
        for equation in self.equations:
            if equation.name in names:
                raise ValueError(f"equation name {equation.name!r} used twice")
            names.add(equation.name)
            if equation.variable in variables:
                raise ValueError(
                    f"variable {equation.variable!r} evolved by more than one equation"
                )
            variables.append(equation.variable)
        reads = merge_reads(equation.reads for equation in self.equations)
        for key in reads:
            if key not in variables:
                raise ValueError(f"terms read {key!r}, which no equation evolves")
        return {variable: reads.get(variable) for variable in variables}

    def _collect_processes(self) -> tuple[StochasticProcess, ...]:
        processes = unique_processes(
            process
            for equation in self.equations
            for process in equation.stochastic_processes
        )
        names: set[str] = set()
        for process in processes:
            if process.name in names:
                raise ValueError(f"stochastic process name {process.name!r} used twice")
            names.add(process.name)
        return processes

    def _check_input_names(self) -> None:
        for variable in self._components:
            if variable in SCALAR_INPUTS:
                raise ValueError(f"variable name {variable!r} is reserved")
        for process in self._processes:
            if process.name in SCALAR_INPUTS:
                raise ValueError(
                    f"stochastic process name {process.name!r} is reserved"
                )
            if process.name in self._components:
                raise ValueError(
                    f"stochastic process {process.name!r} is named like a variable"
                )

    def _inputs(
        self, state: State, time: float, time_step: float
    ) -> dict[str, torch.Tensor]:
        mesh = self.mesh
        scalars = {"time": time, "time_step": time_step}
        return {
            **state,
            **{
                name: torch.tensor(value, dtype=mesh.dtype, device=mesh.device)
                for name, value in scalars.items()
            },
            **{process.name: process.values for process in self._processes},
        }

    def _check_equations(self, stored: Mapping[str, str]) -> None:
        for equation in self.equations:
            name = stored[equation.variable]
            if name != equation.name:
                raise ValueError(
                    f"variable {equation.variable!r} is stored under the equation "
                    f"{name!r} in the latest snapshot, expected {equation.name!r}"
                )

    def _check_saved(self, saved: SavedProcesses) -> None:
        read = {process.name for process in self._processes}
        for name in sorted(read - saved.keys()):
            raise ValueError(
                f"stochastic process {name!r} is missing from the latest snapshot"
            )
        for name in sorted(saved.keys() - read):
            raise ValueError(
                f"the latest snapshot holds the stochastic process {name!r}, "
                f"which no term reads"
            )

    def _saved(self) -> dict[str, Mapping[str, torch.Tensor]]:
        return {process.name: process.saved for process in self._processes}

    def _check_state(self, state: State) -> None:
        for variable in self._components:
            if variable not in state:
                raise ValueError(f"state is missing the variable {variable!r}")
        for key, tensor in state.items():
            if key not in self._components:
                raise ValueError(f"state key {key!r} is evolved by no equation")
            self._check_tensor(key, tensor)

    def _check_tensor(self, key: str, tensor: torch.Tensor) -> None:
        mesh = self.mesh
        components = self._components[key]
        if components is None:
            expected = mesh.spectral_shape
        else:
            expected = components + mesh.spectral_shape
        if tensor.ndim < len(expected) or tensor.shape[-len(expected) :] != expected:
            raise ValueError(
                f"state key {key!r} has shape {tuple(tensor.shape)}, "
                f"expected (..., {', '.join(map(str, expected))})"
            )
        if tensor.dtype != mesh.complex_dtype:
            raise ValueError(
                f"state key {key!r} has dtype {tensor.dtype}, "
                f"expected {mesh.complex_dtype}"
            )
        if tensor.device != mesh.wavenumbers.device:
            raise ValueError(
                f"state key {key!r} is on device {tensor.device}, "
                f"expected {mesh.wavenumbers.device}"
            )

    @torch.inference_mode()
    def _integrate(self, start: _StartingPoint, end: float) -> dict[str, torch.Tensor]:
        integrator = self.integrator
        outputs = self.outputs
        resumed = start.saved is not None
        for process in self._processes:
            if start.saved is None:
                process.start()
            else:
                process.resume(start.saved[process.name])
        state = {key: tensor.clone() for key, tensor in start.state.items()}
        time, step = start.time, start.step
        integrator.setup(
            self.mesh,
            self.equations,
            state,
            self._inputs,
            start.time_step,
            time=time,
            step=step,
        )
        writer: OutputWriter | None = None
        stops = [_Stop(end, False, frozenset())]
        if outputs is not None:
            intervals = {
                name: series.interval for name, series in outputs.time_series.items()
            }
            stops = _stops(time, end, outputs.snapshot_interval, intervals, resumed)
            due = {stop.samples for stop in stops}
            inputs = self._inputs(integrator.state, time, integrator.time_step)
            writer = outputs.open(self.mesh, self.equations, inputs, due, resumed)
        wall_start, step_start = clock.perf_counter(), step
        for stop in stops:
            while time < stop.time:
                taken = integrator.step(time, stop.time)
                time = stop.time if taken == stop.time - time else time + taken
                for process in self._processes:
                    process.advance(taken)
                step += 1
                logger.debug(f"step {step}, time {time:.6g}, time_step {taken:.6g}")
            if writer is not None and stop.samples:
                inputs = self._inputs(integrator.state, time, integrator.time_step)
                writer.sample(stop.samples, inputs, time, step)
            if writer is not None and stop.snapshot:
                proposed = integrator.time_step
                writer.write(integrator.state, self._saved(), time, step, proposed)
                wall = clock.perf_counter()
                cfl_number = integrator.cfl_number
                cfl = "" if cfl_number is None else f"CFL {cfl_number:.3g}, "
                per_step = (wall - wall_start) / max(step - step_start, 1)
                logger.info(
                    f"step {step}, time {time:.6g}, time_step {proposed:.6g}, "
                    f"{cfl}{per_step:.3g} s per step"
                )
                wall_start, step_start = wall, step
        return dict(integrator.state)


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
