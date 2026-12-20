"""Fourth-order Runge-Kutta integrators over a sequence of equations."""

from collections.abc import Mapping, Sequence
from typing import override

from specflow.equation import Equation
from specflow.graph.expressions import Expression, total
from specflow.integrators.base import Integrator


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
        k1 = {e.variable: e.tendency(state, time) for e in equations}
        shifted = self._shifted(state, k1, half_step)
        k2 = {e.variable: e.tendency(shifted, time + half_step) for e in equations}
        shifted = self._shifted(state, k2, half_step)
        k3 = {e.variable: e.tendency(shifted, time + half_step) for e in equations}
        shifted = self._shifted(state, k3, time_step)
        k4 = {e.variable: e.tendency(shifted, time + time_step) for e in equations}
        return {
            v: total(
                [
                    u,
                    time_step / 6 * k1[v],
                    time_step / 3 * k2[v],
                    time_step / 3 * k3[v],
                    time_step / 6 * k4[v],
                ]
            )
            for v, u in state.items()
        }

    @staticmethod
    def _shifted(
        state: Mapping[str, Expression],
        slope: Mapping[str, Expression],
        step: Expression,
    ) -> dict[str, Expression]:
        return {v: u + step * slope[v] for v, u in state.items()}


class IFRK4(Integrator):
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
        half = {e.variable: e.integrating_factor(half_step) for e in equations}
        full = {e.variable: e.integrating_factor(time_step) for e in equations}
        k1 = {e.variable: e.nonlinear_tendency(state, time) for e in equations}
        u2 = {v: half[v] * (u + half_step * k1[v]) for v, u in state.items()}
        k2 = {e.variable: e.nonlinear_tendency(u2, time + half_step) for e in equations}
        u3 = {v: half[v] * u + half_step * k2[v] for v, u in state.items()}
        k3 = {e.variable: e.nonlinear_tendency(u3, time + half_step) for e in equations}
        u4 = {v: full[v] * u + time_step * half[v] * k3[v] for v, u in state.items()}
        k4 = {e.variable: e.nonlinear_tendency(u4, time + time_step) for e in equations}
        return {
            v: total(
                [
                    full[v] * u,
                    time_step / 6 * full[v] * k1[v],
                    time_step / 3 * half[v] * k2[v],
                    time_step / 3 * half[v] * k3[v],
                    time_step / 6 * k4[v],
                ]
            )
            for v, u in state.items()
        }
