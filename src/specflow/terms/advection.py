"""Transport by the velocity, in each of its forms."""

from collections.abc import Mapping
from typing import override

from specflow.graph.expressions import Expression, Multiply
from specflow.numerics.component_axes import Outer
from specflow.numerics.dealiasing import DealiasedProduct
from specflow.numerics.spectral import Divergence
from specflow.terms.base import NonlinearTerm


class Advection(NonlinearTerm):
    """The nonlinear term of transport by the velocity, in a form left to a subclass."""

    def __init__(
        self,
        dealiased_product: type[DealiasedProduct],
        *,
        variable: str,
        velocity: str,
    ) -> None:
        self._dealiased_product = dealiased_product
        self._variable = variable
        self._velocity = velocity


class AdvectionDivergenceFormVector(Advection):
    r"""Advection of a vector in divergence form, $-\partial_j (q_i u_j)$."""

    @override
    def contribution(
        self, state: Mapping[str, Expression], time: Expression
    ) -> Expression:
        flux_spectral = self._dealiased_product(
            state[self._variable], state[self._velocity], Outer
        )
        return -Divergence(flux_spectral)


class AdvectionDivergenceFormScalar(Advection):
    r"""Advection of a scalar in divergence form, $-\partial_j (u_j \theta)$."""

    @override
    def contribution(
        self, state: Mapping[str, Expression], time: Expression
    ) -> Expression:
        flux_spectral = self._dealiased_product(
            state[self._variable], state[self._velocity], Multiply
        )
        return -Divergence(flux_spectral)
