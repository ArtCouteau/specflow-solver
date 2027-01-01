"""Transport by the velocity, in each of its forms."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import override

from specflow.graph.expressions import Expression, Multiply
from specflow.numerics.components import Cross3D, Outer
from specflow.numerics.dealiasing import QuadraticDealiasing
from specflow.numerics.spectral import Curl3D, Divergence
from specflow.terms.base import NonlinearTerm


@dataclass(frozen=True, eq=False)
class Advection(NonlinearTerm):
    """The nonlinear term of transport by the velocity, in a form left to a subclass."""

    dealiasing: type[QuadraticDealiasing]
    velocity: str = field(kw_only=True)


@dataclass(frozen=True, eq=False)
class AdvectionDivergenceFormVector(Advection):
    r"""Advection of a vector in divergence form, $-\partial_j (q_i u_j)$."""

    variable: str = field(kw_only=True)

    @override
    def contribution(
        self, state: Mapping[str, Expression], time: Expression
    ) -> Expression:
        flux_spectral = self.dealiasing(
            state[self.variable], state[self.velocity], Outer
        )
        return -Divergence(flux_spectral)


@dataclass(frozen=True, eq=False)
class AdvectionRotationalFormVector(Advection):
    r"""Advection of the velocity in rotational form, $u \times \omega$, in 3D only.

    It differs from the divergence form by the gradient $\nabla (u^2 / 2)$,
    which only the incompressible projection of the equation removes.
    """

    @override
    def contribution(
        self, state: Mapping[str, Expression], time: Expression
    ) -> Expression:
        velocity_spectral = state[self.velocity]
        return self.dealiasing(velocity_spectral, Curl3D(velocity_spectral), Cross3D)


@dataclass(frozen=True, eq=False)
class AdvectionDivergenceFormScalar(Advection):
    r"""Advection of a scalar in divergence form, $-\partial_j (u_j \theta)$."""

    variable: str = field(kw_only=True)

    @override
    def contribution(
        self, state: Mapping[str, Expression], time: Expression
    ) -> Expression:
        flux_spectral = self.dealiasing(
            state[self.variable], state[self.velocity], Multiply
        )
        return -Divergence(flux_spectral)
