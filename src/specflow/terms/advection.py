"""Transport by the velocity, in each of its forms."""

from collections.abc import Mapping, Sequence
from typing import override

import torch

from specflow import algebra
from specflow.dealiasing import TwoThirdsDealiasing
from specflow.mesh import Mesh
from specflow.stochastic import StochasticProcess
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


class DivergenceAdvection(Advection):
    r"""Advection in divergence form.

    The velocity advects itself, $-\partial_j (u_i u_j)$, and a scalar is advected as
    $-\partial_j (u_j \theta)$.
    """

    @override
    def contribution(self, state: State, time: float) -> torch.Tensor:
        velocity_spectral = state[self._velocity]
        if self._variable == self._velocity:
            flux_spectral = self._dealiasing.product(
                self._velocity_flux, velocity_spectral, velocity_spectral
            )
        else:
            flux_spectral = self._dealiasing.product(
                self._scalar_flux, state[self._variable], velocity_spectral
            )
        return self._mesh.divergence(flux_spectral).neg_()

    def _velocity_flux(
        self, first_physical: torch.Tensor, second_physical: torch.Tensor
    ) -> torch.Tensor:
        return algebra.outer(first_physical, second_physical, self._mesh.dimension)

    def _scalar_flux(
        self, scalar_physical: torch.Tensor, velocity_physical: torch.Tensor
    ) -> torch.Tensor:
        component_axis = -self._mesh.dimension - 1
        return scalar_physical.unsqueeze(component_axis) * velocity_physical
