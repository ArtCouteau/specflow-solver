"""Fourth-order Runge-Kutta integrators over a sequence of equations.

Each evaluates the linear operators through a plan once at ``setup``, and the
nonlinear tendencies through one plan built at ``setup`` and evaluated at every stage
from the stage's state and time and the values of the stochastic processes. Each holds
three stage buffers per variable, allocated once at ``setup``, and advances the bound
state in place.
"""

from collections.abc import Sequence
from typing import override

import torch

from specflow.equation import Equation
from specflow.expressions import Input, Plan
from specflow.integrators.base import Integrator, RunInputs
from specflow.integrators.controllers import TimeStepController
from specflow.mesh import Mesh


class RK4(Integrator):
    """The classical RK4, applying the linear operator explicitly."""

    _mesh: Mesh
    _tendencies: Plan

    def __init__(self, controller: TimeStepController) -> None:
        super().__init__(controller)
        self._equations: tuple[Equation, ...] = ()
        self._state: dict[str, torch.Tensor] = {}
        self._stage: dict[str, torch.Tensor] = {}
        self._slope: dict[str, torch.Tensor] = {}
        self._total: dict[str, torch.Tensor] = {}
        self._operators: dict[str, torch.Tensor] = {}
        self._half_factors: dict[str, torch.Tensor] = {}
        self._full_factors: dict[str, torch.Tensor] = {}

    @override
    def setup(
        self,
        mesh: Mesh,
        equations: Sequence[Equation],
        state: dict[str, torch.Tensor],
        inputs: RunInputs,
        initial_time_step: float | None = None,
        *,
        time: float = 0.0,
        step: int = 0,
    ) -> None:
        self._mesh = mesh
        self._equations = tuple(equations)
        self._state = state
        self._inputs = inputs
        variables = [equation.variable for equation in self._equations]
        expressions = {v: Input(v) for v in variables}
        self._tendencies = Plan(
            {
                e.variable: e.nonlinear_tendency(expressions, Input("time"))
                for e in equations
            },
            mesh,
            name="nonlinear tendency",
        )
        operators = Plan(
            {e.variable: e.linear_operator() for e in self._equations},
            mesh,
            name="linear operator",
        ).evaluate(**inputs(state, time, self.time_step))
        self._operators = {v: operators[v].to(state[v]) for v in variables}
        self._stage = {v: torch.empty_like(state[v]) for v in variables}
        self._slope = {v: torch.empty_like(state[v]) for v in variables}
        self._total = {v: torch.empty_like(state[v]) for v in variables}
        ones = {v: state[v].new_ones(()) for v in variables}
        self._half_factors = ones
        self._full_factors = ones
        self._start(state, initial_time_step, time, step)

    @override
    def step(self, time: float, stop: float) -> float:
        time_step, reached = self._landing(time, stop)
        self._update_factors(time_step)
        state, stage, slope, total = self._state, self._stage, self._slope, self._total
        half, full = self._half_factors, self._full_factors
        variables = self._stage.keys()

        self._evaluate(state, time)
        for v in variables:
            total[v].copy_(slope[v]).mul_(full[v])
            stage[v].copy_(slope[v]).mul_(time_step / 2).add_(state[v]).mul_(half[v])
        self._evaluate(stage, time + time_step / 2)
        for v in variables:
            total[v].addcmul_(half[v], slope[v], value=2)
            stage[v].copy_(state[v]).mul_(half[v]).add_(slope[v], alpha=time_step / 2)
        self._evaluate(stage, time + time_step / 2)
        for v in variables:
            total[v].addcmul_(half[v], slope[v], value=2)
            stage[v].copy_(slope[v]).mul_(half[v]).mul_(time_step)
            stage[v].addcmul_(full[v], state[v])
        self._evaluate(stage, time + time_step)
        for v in variables:
            total[v].add_(slope[v])
            state[v].mul_(full[v]).add_(total[v], alpha=time_step / 6)

        self._finish(state, reached)
        return time_step

    def _evaluate(self, state: dict[str, torch.Tensor], time: float) -> None:
        inputs = self._inputs(state, time, self.time_step)
        tendencies = self._tendencies.evaluate(**inputs)
        for equation in self._equations:
            variable = equation.variable
            slope = self._slope[variable]
            slope.copy_(tendencies[variable])
            self._add_linear(variable, state[variable], slope)

    def _add_linear(
        self,
        variable: str,
        field_spectral: torch.Tensor,
        out_slope_spectral: torch.Tensor,
    ) -> None:
        out_slope_spectral.addcmul_(self._operators[variable], field_spectral)

    def _update_factors(self, time_step: float) -> None:
        pass


class IFRK4(RK4):
    """The Lawson integrating-factor RK4, applying the linear operator exactly."""

    def __init__(self, controller: TimeStepController) -> None:
        super().__init__(controller)
        self._factor_time_step: float | None = None

    @override
    def setup(
        self,
        mesh: Mesh,
        equations: Sequence[Equation],
        state: dict[str, torch.Tensor],
        inputs: RunInputs,
        initial_time_step: float | None = None,
        *,
        time: float = 0.0,
        step: int = 0,
    ) -> None:
        self._factor_time_step = None
        super().setup(
            mesh,
            equations,
            state,
            inputs,
            initial_time_step,
            time=time,
            step=step,
        )

    @override
    def _add_linear(
        self,
        variable: str,
        field_spectral: torch.Tensor,
        out_slope_spectral: torch.Tensor,
    ) -> None:
        pass

    @override
    def _update_factors(self, time_step: float) -> None:
        if time_step == self._factor_time_step:
            return
        self._half_factors = {
            v: operator.mul(time_step / 2).exp_()
            for v, operator in self._operators.items()
        }
        self._full_factors = {
            v: operator.mul(time_step).exp_() for v, operator in self._operators.items()
        }
        self._factor_time_step = time_step
