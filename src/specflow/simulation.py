"""The time integration of a set of equations from an initial state."""

import logging
import math
import time as clock
from collections.abc import Iterable, Iterator, Mapping, Sequence

import torch

from specflow.equation import Equation
from specflow.integrators import Integrator, Stepper
from specflow.mesh import Mesh
from specflow.outputs import Outputs, OutputWriter, TermStates
from specflow.terms import State, StatefulTerm
from specflow.time_step import TimeStepController

LANDING_TOLERANCE = 1e-10

logger = logging.getLogger(__name__)


class Simulation:
    """Equations advanced by an integrator, with time steps from a controller.

    ``run`` starts fresh from a given state and ``resume`` continues the latest
    snapshot of the outputs. With outputs, the output times are the start of the
    directory's first run, every snapshot interval after it, and the end of each
    run; steps are shortened to land on them exactly, so that a resumed run lands
    on the times of the uninterrupted one. The controller proposes a time step once
    per state reached, and a snapshot stores the time step proposed from its state.
    Each stateful term is advanced once after every step, before the diagnostics of
    the step's end, and every snapshot stores its term state.
    """

    def __init__(
        self,
        mesh: Mesh,
        equations: Sequence[Equation],
        integrator: Integrator,
        time_step: TimeStepController,
        outputs: Outputs | None = None,
    ) -> None:
        self.mesh = mesh
        self.equations = tuple(equations)
        self.integrator = integrator
        self.time_step = time_step
        self.outputs = outputs
        self._components = self._check_consistency()
        self._stateful_terms = self._find_stateful_terms()

    def run(self, state: State, start: float, end: float) -> dict[str, torch.Tensor]:
        """Return the state at ``end``, integrated from ``state`` at ``start``.

        The run starts fresh: it resets every term state, and its outputs refuse a
        directory that holds snapshots. The tensors of ``state`` are copied once and
        never modified; the run executes under inference mode, so the returned
        tensors are inference tensors.
        """
        _check_end(start, end)
        self._check_state(state)
        self.time_step.reset()
        outputs = self.outputs
        if outputs is None:
            return self._run(state, None, start, [end], None)
        writer = outputs.open(self.mesh, self._equation_names(), start)
        stops = _output_times(start, start, end, outputs.snapshot_interval, False)
        return self._run(state, None, start, stops, writer)

    def resume(self, end: float) -> dict[str, torch.Tensor]:
        """Return the state at ``end``, continuing the latest snapshot of the outputs.

        The run starts from the snapshot's state, time, proposed time step and term
        states, and executes under inference mode, so the returned tensors are
        inference tensors.

        Raises:
            ValueError: The simulation has no outputs, a variable is stored under
                another equation's name, a stateful term has no term state in the
                snapshot, or the snapshot holds a term state that no term claims.
            FileNotFoundError: The output directory holds no snapshot.
        """
        outputs = self.outputs
        if outputs is None:
            raise ValueError("a simulation without outputs has nothing to resume")
        snapshot = outputs.latest_snapshot(self.mesh)
        time = snapshot.time
        _check_end(time, end)
        self._check_state(snapshot.state)
        self._check_equations(snapshot.equations)
        self._check_term_states(snapshot.term_states)
        self.time_step.reset(snapshot.time_step)
        writer = outputs.open(
            self.mesh, self._equation_names(), snapshot.start, resumed=True
        )
        interval = outputs.snapshot_interval
        stops = _output_times(snapshot.start, time, end, interval, True)
        return self._run(snapshot.state, snapshot.term_states, time, stops, writer)

    def _run(
        self,
        state: State,
        term_states: TermStates | None,
        start: float,
        stops: Iterable[float],
        writer: OutputWriter | None,
    ) -> dict[str, torch.Tensor]:
        with torch.inference_mode():
            for equation, term in self._stateful_terms:
                if term_states is None:
                    term.reset()
                else:
                    term.load(term_states[equation][term.name])
            owned = {key: tensor.clone() for key, tensor in state.items()}
            stepper = self.integrator.start(self.equations, owned)
            self._integrate(stepper, owned, start, stops, writer)
        return owned

    def _equation_names(self) -> dict[str, str]:
        return {equation.variable: equation.name for equation in self.equations}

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
        reads = _merge_reads(
            term.reads for equation in self.equations for term in equation.terms
        )
        for key in reads:
            if key not in variables:
                raise ValueError(f"terms read {key!r}, which no equation evolves")
        return {variable: reads.get(variable) for variable in variables}

    def _find_stateful_terms(self) -> list[tuple[str, StatefulTerm]]:
        stateful: list[tuple[str, StatefulTerm]] = []
        for equation in self.equations:
            for term in equation.terms:
                if not isinstance(term, StatefulTerm):
                    continue
                stateful.append((equation.name, term))
        return stateful

    def _check_equations(self, stored: Mapping[str, str]) -> None:
        for equation in self.equations:
            name = stored[equation.variable]
            if name != equation.name:
                raise ValueError(
                    f"variable {equation.variable!r} is stored under the equation "
                    f"{name!r} in the latest snapshot, expected {equation.name!r}"
                )

    def _check_term_states(self, term_states: TermStates) -> None:
        claimed = {f"{equation}/{term.name}" for equation, term in self._stateful_terms}
        stored = {
            f"{equation}/{term}"
            for equation, terms in term_states.items()
            for term in terms
        }
        for name in sorted(claimed - stored):
            raise ValueError(f"term {name} has no term state in the latest snapshot")
        for name in sorted(stored - claimed):
            raise ValueError(
                f"the latest snapshot holds the term state of {name}, "
                f"which no term claims"
            )

    def _term_states(self) -> dict[str, dict[str, Mapping[str, torch.Tensor]]]:
        term_states: dict[str, dict[str, Mapping[str, torch.Tensor]]] = {}
        for equation, term in self._stateful_terms:
            term_states.setdefault(equation, {})[term.name] = term.term_state
        return term_states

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

    def _integrate(
        self,
        stepper: Stepper,
        state: State,
        start: float,
        stops: Iterable[float],
        writer: OutputWriter | None,
    ) -> None:
        time = start
        step = 0 if writer is None else writer.step
        proposed = self._propose(state, time, step)
        wall_start, step_start = clock.perf_counter(), step
        if writer is not None and not writer.resumed:
            writer.sample(state, time, step)
        for stop in stops:
            while time < stop:
                if stop - time <= proposed * (1 + LANDING_TOLERANCE):
                    taken = stop - time
                    stepper.step(time, taken)
                    time = stop
                else:
                    taken = proposed
                    stepper.step(time, taken)
                    time += taken
                for _, term in self._stateful_terms:
                    term.advance(taken)
                step += 1
                logger.debug(f"step {step}, time {time:.6g}, time_step {taken:.6g}")
                if writer is not None:
                    writer.sample(state, time, step)
                proposed = self._propose(state, time, step)
            if writer is not None:
                writer.write(state, self._term_states(), time, step, proposed)
                wall = clock.perf_counter()
                cfl_number = self.time_step.cfl_number
                cfl = "" if cfl_number is None else f"CFL {cfl_number:.3g}, "
                per_step = (wall - wall_start) / max(step - step_start, 1)
                logger.info(
                    f"step {step}, time {time:.6g}, time_step {proposed:.6g}, "
                    f"{cfl}{per_step:.3g} s per step"
                )
                wall_start, step_start = wall, step

    def _propose(self, state: State, time: float, step: int) -> float:
        proposed = self.time_step.propose(self.mesh, state)
        cfl_number = self.time_step.cfl_number
        if cfl_number is not None and not math.isfinite(cfl_number):
            raise FloatingPointError(
                f"CFL number is not finite at step {step}, time {time:.6g}"
            )
        return proposed


def _check_end(start: float, end: float) -> None:
    if not end >= start:
        raise ValueError(f"end {end} is before start {start}")


def _output_times(
    start: float, time: float, end: float, interval: float, resumed: bool
) -> Iterator[float]:
    index = max(0, math.floor((time - start) / interval))
    while resumed and start + index * interval - time <= LANDING_TOLERANCE * interval:
        index += 1
    while end - (start + index * interval) > LANDING_TOLERANCE * interval:
        yield start + index * interval
        index += 1
    if end > time or not resumed:
        yield end


def _merge_reads(
    reads: Iterable[Mapping[str, tuple[int, ...]]],
) -> dict[str, tuple[int, ...]]:
    merged: dict[str, tuple[int, ...]] = {}
    for one in reads:
        for key, components in one.items():
            if merged.setdefault(key, components) != components:
                raise ValueError(
                    f"terms read {key!r} with component shapes "
                    f"{merged[key]} and {components}"
                )
    return merged
