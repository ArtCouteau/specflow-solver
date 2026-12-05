"""Transport by the velocity, in each of its forms."""

from collections.abc import Mapping, Sequence
from functools import partial
from typing import override

import torch

from specflow.mesh import Mesh
from specflow.numerics.dealiasing import TwoThirdsDealiasing
from specflow.physics.stochastic import StochasticProcess
from specflow.physics.transport import momentum_flux, scalar_flux
from specflow.terms.base import NonlinearTerm, State


class Advection(NonlinearTerm):
    """The nonlinear term of transport by the velocity, in a form left to a subclass.

    The velocity advects itself and any other variable is a scalar. The product is
    dealiased; the term is not projected.
    """

    def __init__(
        self,
        mesh: Mesh,
        dealiasing: TwoThirdsDealiasing,
        variable: str,
        velocity: str = "velocity",
    ) -> None:
        self._mesh = mesh
        self._dealiasing = dealiasing
        self._variable = variable
        self._velocity = velocity

    @property
    @override
    def name(self) -> str:
        return "advection"

    @property
    @override
    def reads(self) -> Mapping[str, tuple[int, ...]]:
        return {self._velocity: (self._mesh.dimension,), self._variable: self._shape}

    @property
    @override
    def stochastic_processes(self) -> Sequence[StochasticProcess]:
        return ()

    @property
    def _shape(self) -> tuple[int, ...]:
        if self._variable == self._velocity:
            return (self._mesh.dimension,)
        return ()


class AdvectionDivergenceForm(Advection):
    r"""Advection in divergence form.

    The velocity advects itself, $-\partial_j (u_i u_j)$, and a scalar is advected as
    $-\partial_j (u_j \theta)$.
    """

    @override
    def contribution(self, state: State, time: float) -> torch.Tensor:
        velocity_spectral = state[self._velocity]
        if self._variable == self._velocity:
            flux_spectral = self._dealiasing.product(
                partial(momentum_flux, self._mesh),
                velocity_spectral,
                velocity_spectral,
            )
        else:
            flux_spectral = self._dealiasing.product(
                partial(scalar_flux, self._mesh),
                state[self._variable],
                velocity_spectral,
            )
        return self._mesh.divergence(flux_spectral).neg_()
