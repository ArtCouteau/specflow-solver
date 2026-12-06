"""Fourth-order Runge-Kutta integrators over a sequence of equations.

Each builds, from the equations, the state after a step as expressions of the state,
the time and the time step at its start, so that the step plan evaluates the four
stages in one pass.
"""

from collections.abc import Mapping, Sequence
from typing import override

from specflow.equation import Equation
from specflow.graph.expressions import Expression
from specflow.integrators.base import Integrator
from specflow.numerics.operations import Exp


class RK4(Integrator):
    """The classical RK4, applying the linear operator explicitly."""

    @override
    def advanced(
        self,
        equations: Sequence[Equation],
        state: Mapping[str, Expression],
        time: Expression,
        time_step: Expression,
    ) -> dict[str, Expression]:
        half_step = 0.5 * time_step
        k1 = _tendency(equations, state, time)
        k2 = _tendency(equations, _shifted(state, k1, half_step), time + half_step)
        k3 = _tendency(equations, _shifted(state, k2, half_step), time + half_step)
        k4 = _tendency(equations, _shifted(state, k3, time_step), time + time_step)
        return {
            v: u + time_step / 6 * (k1[v] + 2 * k2[v] + 2 * k3[v] + k4[v])
            for v, u in state.items()
        }


class IFRK4(RK4):
    """The Lawson integrating-factor RK4, applying the linear operator exactly."""

    @override
    def advanced(
        self,
        equations: Sequence[Equation],
        state: Mapping[str, Expression],
        time: Expression,
        time_step: Expression,
    ) -> dict[str, Expression]:
        half_step = 0.5 * time_step
        half = _factors(equations, half_step)
        full = _factors(equations, time_step)
        k1 = _nonlinear(equations, state, time)
        u2 = {v: half[v] * (u + half_step * k1[v]) for v, u in state.items()}
        k2 = _nonlinear(equations, u2, time + half_step)
        u3 = {v: half[v] * u + half_step * k2[v] for v, u in state.items()}
        k3 = _nonlinear(equations, u3, time + half_step)
        u4 = {v: full[v] * u + time_step * half[v] * k3[v] for v, u in state.items()}
        k4 = _nonlinear(equations, u4, time + time_step)
        slopes = {
            v: full[v] * k1[v] + 2 * half[v] * k2[v] + 2 * half[v] * k3[v] + k4[v]
            for v in state
        }
        return {v: full[v] * u + time_step / 6 * slopes[v] for v, u in state.items()}


def _tendency(
    equations: Sequence[Equation], state: Mapping[str, Expression], time: Expression
) -> dict[str, Expression]:
    return {
        e.variable: e.linear_operator() * state[e.variable]
        + e.nonlinear_tendency(state, time)
        for e in equations
    }


def _factors(
    equations: Sequence[Equation], time_step: Expression
) -> dict[str, Expression]:
    return {e.variable: Exp(e.linear_operator() * time_step) for e in equations}


def _nonlinear(
    equations: Sequence[Equation], state: Mapping[str, Expression], time: Expression
) -> dict[str, Expression]:
    return {e.variable: e.nonlinear_tendency(state, time) for e in equations}


def _shifted(
    state: Mapping[str, Expression], slope: Mapping[str, Expression], step: Expression
) -> dict[str, Expression]:
    return {v: u + step * slope[v] for v, u in state.items()}
