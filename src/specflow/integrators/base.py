"""The interface of an integrator, which owns its time stepping."""

import math
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence

import torch

from specflow.equation import Equation
from specflow.graph.expressions import Expression, Capture
from specflow.graph.plan import Plan
from specflow.graph.state import State
from specflow.integrators.limiters import Limit, TimeStepLimiter
from specflow.mesh import Mesh

LANDING_TOLERANCE = 1e-10
GIVEN = "time_step"
RESTORED = "snapshot"
GROWTH = "max_growth"


class Integrator(ABC):
    """A time-integration scheme with its time-step limiters.

    Without limiters it always proposes ``time_step``. With limiters, the first
    proposal of a run is ``time_step``, or the snapshot's proposal on resuming,
    and every later one is the smallest of the limiters' bounds and of
    ``max_growth`` times the previous proposal.

    It owns the capture of the time step taken, which its step plan reads, and the
    capture of the proposed time step, which outputs may read; both are 0-D float64
    tensors on the CPU.
    """

    _plan: Plan
    _bounds: Plan | None
    _state: State

    def __init__(
        self,
        time_step: float,
        limiters: Sequence[TimeStepLimiter] = (),
        max_growth: float = 1.2,
    ) -> None:
        Integrator._check_time_step(time_step)
        if not (math.isfinite(max_growth) and max_growth >= 1):
            raise ValueError(
                f"max growth must be finite and at least 1, got {max_growth}"
            )
        names = [limiter.name for limiter in limiters]
        for name in names:
            if names.count(name) > 1 or name in (GIVEN, RESTORED, GROWTH):
                raise ValueError(f"limiter name {name!r} is used twice or reserved")
        self.initial_time_step = time_step
        self.limiters = tuple(limiters)
        self.max_growth = max_growth
        self.time_step_taken = Capture(
            "time_step_taken", torch.tensor(math.nan, dtype=torch.float64)
        )
        self.proposed_time_step = Capture(
            "proposed_time_step", torch.tensor(math.nan, dtype=torch.float64)
        )
        self._rates: dict[str, float] = {}
        self._proposed_by = GIVEN

    def setup(
        self,
        mesh: Mesh,
        equations: Sequence[Equation],
        state: State,
        time: float,
        initial_time_step: float | None = None,
    ) -> None:
        """Hold ``state``, at ``time``, and make the first proposal of a run.

        A resumed run passes the snapshot's proposal as ``initial_time_step``.
        """
        if initial_time_step is not None:
            Integrator._check_time_step(initial_time_step)
        self._state = state
        variables = {e.variable: state[e.variable] for e in equations}
        advanced = self.advanced(equations, variables, state.time, self.time_step_taken)
        self._plan = Plan(advanced, mesh, name="step")
        rates = {limiter.name: limiter.rate(state) for limiter in self.limiters}
        self._bounds = Plan(rates, mesh, name="bounds") if rates else None
        self._evaluate_rates(time)
        if initial_time_step is None or not self.limiters:
            self._hold(self.initial_time_step, GIVEN)
        else:
            self._hold(initial_time_step, RESTORED)

    def step(self, time: float, stop: float) -> tuple[float, float]:
        """Advance the state towards ``stop``, in place, and propose the next step."""
        proposed = self.time_step
        if stop - time <= proposed * (1 + LANDING_TOLERANCE):
            time_step, reached = stop - time, stop
        else:
            time_step, reached = proposed, time + proposed
        self.time_step_taken.tensor.fill_(time_step)
        self._state.update(self._plan.evaluate(), reached)
        self._propose(reached)
        return time_step, reached

    def restore(self, proposed: float) -> None:
        """Hold a proposed time step, such as one a snapshot saved."""
        Integrator._check_time_step(proposed)
        self.proposed_time_step.tensor.fill_(proposed)
        self._proposed_by = RESTORED

    @abstractmethod
    def advanced(
        self,
        equations: Sequence[Equation],
        state: Mapping[str, Expression],
        time: Expression,
        time_step: Expression,
    ) -> dict[str, Expression]:
        """Return the expression of each variable after a step, by name."""

    @property
    def state(self) -> State:
        """The state held by ``setup``, which every step updates in place."""
        return self._state

    @property
    def time_step(self) -> float:
        """The time step proposed from the current state."""
        return self.proposed_time_step.tensor.item()

    @property
    def captures(self) -> frozenset[Capture]:
        """The captures the step and bounds plans read, once ``setup`` builds them."""
        if self._bounds is None:
            return self._plan.captures
        return self._plan.captures | self._bounds.captures

    @property
    def limits(self) -> dict[str, Limit]:
        """Each limiter's value at the proposed time step and its bound, by name."""
        proposed = self.time_step
        limits: dict[str, Limit] = {}
        for limiter in self.limiters:
            rate = self._rates[limiter.name]
            bound = limiter.target / rate if rate > 0 else math.inf
            limits[limiter.name] = Limit(proposed * rate, bound)
        return limits

    @property
    def proposed_by(self) -> str:
        """What set the proposal: a limiter's name or a reserved name.

        The reserved names are ``max_growth``, ``time_step`` (the time step given)
        and ``snapshot`` (the proposal a resumed run starts from).
        """
        return self._proposed_by

    @staticmethod
    def _check_time_step(time_step: float) -> None:
        if not (math.isfinite(time_step) and time_step > 0):
            raise ValueError(f"time step must be positive and finite, got {time_step}")

    def _propose(self, time: float) -> None:
        self._evaluate_rates(time)
        if not self.limiters:
            self._hold(self.initial_time_step, GIVEN)
            return
        proposed, proposed_by = self.max_growth * self.time_step, GROWTH
        for name, limit in self.limits.items():
            if limit.bound < proposed:
                proposed, proposed_by = limit.bound, name
        self._hold(proposed, proposed_by)

    def _evaluate_rates(self, time: float) -> None:
        if self._bounds is None:
            return
        rates = {name: rate.item() for name, rate in self._bounds.evaluate().items()}
        for name, rate in rates.items():
            if not math.isfinite(rate):
                raise FloatingPointError(
                    f"rate of limiter {name!r} is not finite at time {time:.6g}"
                )
        self._rates = rates

    def _hold(self, proposed: float, proposed_by: str) -> None:
        self.restore(proposed)
        self._proposed_by = proposed_by
