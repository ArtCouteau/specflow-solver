"""Transport by the velocity, in each of its forms."""

from collections.abc import Mapping, Sequence
from typing import override

from specflow.graph.expressions import Expression, Multiply
from specflow.numerics.dealiasing import TwoThirdsDealiasing
from specflow.numerics.operations import Divergence, Outer
from specflow.physics.stochastic import StochasticProcess
from specflow.terms.base import NonlinearTerm


class Advection(NonlinearTerm):
    """The nonlinear term of transport by the velocity, in a form left to a subclass.

    ``variable`` is the state key of the advected variable and ``velocity`` that of the
    advecting velocity. The product is dealiased; the term is not projected.
    """

    def __init__(
        self, dealiasing: TwoThirdsDealiasing, *, variable: str, velocity: str
    ) -> None:
        self._dealiasing = dealiasing
        self._variable = variable
        self._velocity = velocity

    @property
    @override
    def stochastic_processes(self) -> Sequence[StochasticProcess]:
        return ()


class AdvectionDivergenceFormVector(Advection):
    r"""Advection of a vector in divergence form, $-\partial_j (q_i u_j)$.

    When the variable is the velocity, it advects itself and is transformed once.
    """

    @override
    def contribution(
        self, state: Mapping[str, Expression], time: Expression
    ) -> Expression:
        flux_spectral = self._dealiasing.product(
            Outer, state[self._variable], state[self._velocity]
        )
        return -Divergence(flux_spectral)


class AdvectionDivergenceFormScalar(Advection):
    r"""Advection of a scalar in divergence form, $-\partial_j (u_j \theta)$."""

    @override
    def contribution(
        self, state: Mapping[str, Expression], time: Expression
    ) -> Expression:
        flux_spectral = self._dealiasing.product(
            Multiply, state[self._variable], state[self._velocity]
        )
        return -Divergence(flux_spectral)
