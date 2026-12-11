"""The interface of an integrator, which owns its time stepping."""

import math
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence

import torch

from specflow.equation import Equation
from specflow.graph.expressions import Capture, Expression
from specflow.graph.plan import Plan, PlanOptions
from specflow.graph.state import TIME, State
from specflow.integrators.limiters import Limit, TimeStepLimiter
from specflow.mesh import Mesh

LANDING_TOLERANCE = 1e-10
GIVEN = "time_step"
GROWTH = "max_growth"


class Integrator(ABC):
    """A time-integration scheme with its time-step limiters.

    Without limiters it always proposes ``time_step``. With limiters, the first
    proposal of a run is ``time_step``, or the snapshot's proposal on resuming,
    and every later one is the smallest of the limiters' maximum time steps and of
    ``max_growth`` times the previous proposal.

    It owns the capture of the time step taken, which its step plan reads, and the
    capture of the proposed time step, which outputs may read; both are 0-D float64
    tensors on the CPU, written only by the integrator.
    """

    _step_plan: Plan
    _limiter_rate_plan: Plan | None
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
            if names.count(name) > 1 or name in (GIVEN, GROWTH):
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
        *,
        options: PlanOptions = PlanOptions(),
    ) -> None:
        """Build the step plan and the limiter rate plan on ``state``."""
        self._state = state
        variables = {e.variable: state[e.variable] for e in equations}
        advanced = self.advanced(
            equations, variables, state[TIME], self.time_step_taken
        )
        self._step_plan = Plan(advanced, mesh, name="step", options=options)
        rates = {limiter.name: limiter.rate(state) for limiter in self.limiters}
        self._limiter_rate_plan = (
            Plan(rates, mesh, name="limiter_rates", options=options) if rates else None
        )
        self._rates = {}

    def start(
        self,
        values: Mapping[str, torch.Tensor],
        restored_time_step: float | None = None,
    ) -> None:
        """Check the limiter rates at the first ``values`` and hold the first proposal.

        A resumed run passes the snapshot's proposal as ``restored_time_step``,
        which only an integrator with limiters continues from.
        """
        self._evaluate_rates(values)
        if restored_time_step is None or not self.limiters:
            self._hold(self.initial_time_step, GIVEN)
        else:
            self._hold(restored_time_step, GIVEN)

    def step(
        self, values: Mapping[str, torch.Tensor], time_step: float, time: float
    ) -> dict[str, torch.Tensor]:
        """Return the values at ``time``, a step of ``time_step`` after ``values``.

        The caller gives the time reached, so that a step landing on a stop
        reaches it exactly, whatever the dtype of the values' time.
        """
        self.time_step_taken.tensor.fill_(time_step)
        variables = self._step_plan.evaluate(values)
        return {**variables, TIME: self._state.time_value(time)}

    def propose_time_step(self, values: Mapping[str, torch.Tensor]) -> float:
        """Propose the next time step from ``values``, and return it."""
        self._evaluate_rates(values)
        if self.limiters:
            proposed, proposed_by = self.max_growth * self.time_step, GROWTH
            for name, limit in self.limits.items():
                if limit.max_time_step < proposed:
                    proposed, proposed_by = limit.max_time_step, name
            self._hold(proposed, proposed_by)
        return self.time_step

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
    def time_step(self) -> float:
        """The time step proposed last."""
        return self.proposed_time_step.tensor.item()

    @property
    def plans(self) -> tuple[Plan, ...]:
        """The plans built by ``setup``: the step plan, then the limiter rate plan."""
        if self._limiter_rate_plan is None:
            return (self._step_plan,)
        return (self._step_plan, self._limiter_rate_plan)

    @property
    def captures(self) -> frozenset[Capture]:
        """The captures the integrator's plans read, once ``setup`` builds them."""
        if self._limiter_rate_plan is None:
            return self._step_plan.captures
        return self._step_plan.captures | self._limiter_rate_plan.captures

    @property
    def limits(self) -> dict[str, Limit]:
        """Each limiter's value and maximum time step, by name.

        It is empty until ``start``.
        """
        proposed = self.time_step
        limits: dict[str, Limit] = {}
        for limiter in self.limiters:
            rate = self._rates.get(limiter.name)
            if rate is None:
                continue
            max_time_step = limiter.target / rate if rate > 0 else math.inf
            limits[limiter.name] = Limit(proposed * rate, max_time_step)
        return limits

    @property
    def proposed_by(self) -> str:
        """What set the proposal: a limiter's name or a reserved name.

        The reserved names are ``max_growth`` and ``time_step`` (the first
        proposal of a run).
        """
        return self._proposed_by

    @staticmethod
    def _check_time_step(time_step: float) -> None:
        if not (math.isfinite(time_step) and time_step > 0):
            raise ValueError(f"time step must be positive and finite, got {time_step}")

    def _evaluate_rates(self, values: Mapping[str, torch.Tensor]) -> None:
        if self._limiter_rate_plan is None:
            return
        evaluated = self._limiter_rate_plan.evaluate(values)
        rates = {name: rate.item() for name, rate in evaluated.items()}
        for name, rate in rates.items():
            if not math.isfinite(rate):
                raise FloatingPointError(
                    f"rate of limiter {name!r} is not finite at time "
                    f"{values[TIME].item():.6g}"
                )
        self._rates = rates

    def _hold(self, proposed: float, proposed_by: str) -> None:
        Integrator._check_time_step(proposed)
        self.proposed_time_step.tensor.fill_(proposed)
        self._proposed_by = proposed_by
