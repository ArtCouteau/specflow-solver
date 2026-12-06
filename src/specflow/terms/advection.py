"""Transport by the velocity, in each of its forms."""

from collections.abc import Mapping, Sequence
from typing import override

from specflow.graph.expressions import Expression
from specflow.numerics.dealiasing import TwoThirdsDealiasing
from specflow.numerics.operations import Divergence
from specflow.physics.stochastic import StochasticProcess
from specflow.physics.transport import MomentumFlux, ScalarFlux
from specflow.terms.base import NonlinearTerm


class Advection(NonlinearTerm):
    """The nonlinear term of transport by the velocity, in a form left to a subclass.

    The velocity advects itself and any other variable is a scalar. The product is
    dealiased; the term is not projected.
    """

    def __init__(
        self,
        dealiasing: TwoThirdsDealiasing,
        variable: str,
        velocity: str = "velocity",
    ) -> None:
        self._dealiasing = dealiasing
        self._variable = variable
        self._velocity = velocity

    @property
    @override
    def stochastic_processes(self) -> Sequence[StochasticProcess]:
        return ()


class AdvectionDivergenceForm(Advection):
    r"""Advection in divergence form.

    The velocity advects itself, $-\partial_j (u_i u_j)$, and a scalar is advected as
    $-\partial_j (u_j \theta)$.
    """

    @override
    def contribution(
        self, state: Mapping[str, Expression], time: Expression
    ) -> Expression:
        velocity_spectral = state[self._velocity]
        if self._variable == self._velocity:
            flux_spectral = self._dealiasing.product(
                MomentumFlux, velocity_spectral, velocity_spectral
            )
        else:
            flux_spectral = self._dealiasing.product(
                ScalarFlux, state[self._variable], velocity_spectral
            )
        return -Divergence(flux_spectral)
