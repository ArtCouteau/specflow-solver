"""The time integration of a set of equations from an initial state."""

import logging
import math
import time as clock
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass

import torch

from specflow.equation import Equation
from specflow.integrators import LANDING_TOLERANCE, Integrator
from specflow.mesh import Mesh
from specflow.outputs import Outputs, OutputWriter, TermStates
from specflow.terms import State, StatefulTerm

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class _StartingPoint:
    state: State
    time: float
    step: int
    time_step: float | None
    term_states: TermStates | None


class Simulation:
    """Equations advanced by an integrator, which owns its time-step controller.

    ``run`` starts fresh at time 0 from a given state and ``resume`` continues the
    latest snapshot of the outputs. With outputs, the output times are the multiples
    of the snapshot interval and the end of each run; the integrator lands on them
    exactly, so that a resumed run lands on the times of the uninterrupted one. A
    snapshot stores the time step the integrator proposed from its state.
    Each stateful term, an instance used in one place only, is advanced once after
    every step, before the diagnostics of the step's end, and every snapshot stores
    its term state. A fresh run with outputs always writes a snapshot at time 0.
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
        self._stateful_terms = self._find_stateful_terms()

    def run(self, state: State, end: float) -> dict[str, torch.Tensor]:
        """Return the state at ``end``, integrated from ``state`` at time 0.

        The run starts fresh: at step 0, with the controller's initial time step and
        every term state reset, and its outputs refuse a directory that holds
        snapshots. The tensors of ``state`` are copied once and never modified; the
        run executes under inference mode, so the returned tensors are inference
        tensors.

        Raises:
            ValueError: ``end`` is before 0, or the state does not match the
                equations and the mesh.
        """
        _check_end(0.0, end)
        self._check_state(state)
        return self._integrate(_StartingPoint(state, 0.0, 0, None, None), end)

    def resume(self, end: float) -> dict[str, torch.Tensor]:
        """Return the state at ``end``, continuing the latest snapshot of the outputs.

        The run starts from the snapshot's state, time, step, proposed time step and
        term states, and executes under inference mode, so the returned tensors are
        inference tensors.

        Raises:
            ValueError: The simulation has no outputs, ``end`` is before the
                snapshot's time, a variable is stored under another equation's name,
                a stateful term has no term state in the snapshot, or the snapshot
                holds a term state that no term claims.
            FileNotFoundError: The output directory holds no snapshot.
        """
        outputs = self.outputs
        if outputs is None:
            raise ValueError("a simulation without outputs has nothing to resume")
        snapshot = outputs.latest_snapshot(self.mesh)
        _check_end(snapshot.time, end)
        self._check_state(snapshot.state)
        self._check_equations(snapshot.equations)
        self._check_term_states(snapshot.term_states)
        start = _StartingPoint(
            snapshot.state,
            snapshot.time,
            snapshot.step,
            snapshot.time_step,
            snapshot.term_states,
        )
        return self._integrate(start, end)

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
                if any(term is other for _, other in stateful):
                    raise ValueError(
                        f"stateful term {term.name!r} used more than once; "
                        f"give each use its own instance"
                    )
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

    @torch.inference_mode()
    def _integrate(self, start: _StartingPoint, end: float) -> dict[str, torch.Tensor]:
        integrator = self.integrator
        outputs = self.outputs
        resumed = start.term_states is not None
        writer: OutputWriter | None = None
        stops: Iterable[float] = [end]
        if outputs is not None:
            writer = outputs.open(self.mesh, self._equation_names(), resumed)
            interval = outputs.snapshot_interval
            stops = _output_times(start.time, end, interval, resumed)
        for equation, term in self._stateful_terms:
            if start.term_states is None:
                term.reset()
            else:
                term.load(start.term_states[equation][term.name])
        state = {key: tensor.clone() for key, tensor in start.state.items()}
        time, step = start.time, start.step
        integrator.setup(self.equations, state, start.time_step, time=time, step=step)
        wall_start, step_start = clock.perf_counter(), step
        if writer is not None and not resumed:
            writer.sample(state, time, step)
        for stop in stops:
            while time < stop:
                taken = integrator.step(time, stop)
                time = stop if taken == stop - time else time + taken
                for _, term in self._stateful_terms:
                    term.advance(taken)
                step += 1
                logger.debug(f"step {step}, time {time:.6g}, time_step {taken:.6g}")
                if writer is not None:
                    writer.sample(state, time, step)
            if writer is not None:
                proposed = integrator.time_step
                writer.write(state, self._term_states(), time, step, proposed)
                wall = clock.perf_counter()
                cfl_number = integrator.cfl_number
                cfl = "" if cfl_number is None else f"CFL {cfl_number:.3g}, "
                per_step = (wall - wall_start) / max(step - step_start, 1)
                logger.info(
                    f"step {step}, time {time:.6g}, time_step {proposed:.6g}, "
                    f"{cfl}{per_step:.3g} s per step"
                )
                wall_start, step_start = wall, step
        return state


def _check_end(time: float, end: float) -> None:
    if not end >= time:
        raise ValueError(f"end {end} is before {time:g}")


def _output_times(
    time: float, end: float, interval: float, resumed: bool
) -> Iterator[float]:
    if not resumed:
        yield time
    index = math.floor(time / interval) + 1
    while index * interval - time <= LANDING_TOLERANCE * interval:
        index += 1
    while end - index * interval > LANDING_TOLERANCE * interval:
        yield index * interval
        index += 1
    if end > time:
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
