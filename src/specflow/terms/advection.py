"""Transport by the velocity, in each of its forms."""

from collections.abc import Mapping
from typing import override

from specflow.graph.expressions import Expression, Multiply
from specflow.numerics.components import CrossProduct, Outer
from specflow.numerics.dealiasing import QuadraticDealiasing
from specflow.numerics.spectral import Divergence
from specflow.physics.kinematics import VorticitySpectral
from specflow.terms.base import NonlinearTerm


class Advection(NonlinearTerm):
    """The nonlinear term of transport by the velocity, in a form left to a subclass."""

    def __init__(
        self,
        dealiasing: type[QuadraticDealiasing],
        *,
        variable: str,
        velocity: str,
    ) -> None:
        self._dealiasing = dealiasing
        self._variable = variable
        self._velocity = velocity


class AdvectionDivergenceFormVector(Advection):
    r"""Advection of a vector in divergence form, $-\partial_j (q_i u_j)$."""

    @override
    def contribution(
        self, state: Mapping[str, Expression], time: Expression
    ) -> Expression:
        flux_spectral = self._dealiasing(
            state[self._variable], state[self._velocity], Outer
        )
        return -Divergence(flux_spectral)


class AdvectionRotationalFormVector(Advection):
    r"""Advection of the velocity in rotational form, $u \times \omega$.

    In 2D the vorticity is its scalar component normal to the plane, so the
    term is $(u_y \omega, -u_x \omega)$. It differs from the divergence form
    by the gradient $\nabla (u^2 / 2)$, which only the incompressible
    projection of the equation removes.
    """

    def __init__(self, dealiasing: type[QuadraticDealiasing], *, velocity: str) -> None:
        super().__init__(dealiasing, variable=velocity, velocity=velocity)

    @override
    def contribution(
        self, state: Mapping[str, Expression], time: Expression
    ) -> Expression:
        velocity_spectral = state[self._velocity]
        return self._dealiasing(
            velocity_spectral, VorticitySpectral(velocity_spectral), CrossProduct
        )


class AdvectionDivergenceFormScalar(Advection):
    r"""Advection of a scalar in divergence form, $-\partial_j (u_j \theta)$."""

    @override
    def contribution(
        self, state: Mapping[str, Expression], time: Expression
    ) -> Expression:
        flux_spectral = self._dealiasing(
            state[self._variable], state[self._velocity], Multiply
        )
        return -Divergence(flux_spectral)
