"""Stresses of the velocity modelled from its gradient, in each of their forms."""

from abc import abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass
from typing import override

from specflow.graph.expressions import Expression
from specflow.numerics.spectral import Divergence, ToSpectral
from specflow.physics.kinematics import StrainRateTensorPhysical
from specflow.physics.rheology import (
    CarreauStressPhysical,
    CarreauViscosityPhysical,
    SmagorinskyStressPhysical,
    SmagorinskyViscosityPhysical,
)
from specflow.terms.base import NonlinearTerm


@dataclass(frozen=True, eq=False, kw_only=True)
class StressClosure(NonlinearTerm):
    r"""The nonlinear term $\partial_j \sigma_{ij}$ of a stress left to a subclass.

    The stress is formed at the mesh points and multiplied by ``filter_spectral``
    in spectral space. ``None`` leaves it unfiltered: its modes beyond the band of
    the dealiased product then make advection alias.
    """

    velocity: str
    filter_spectral: Expression | None

    @abstractmethod
    def stress_physical(self, velocity_spectral: Expression) -> Expression:
        r"""Return $\sigma_{ij}$ at the mesh points, signed as in the equation."""

    @abstractmethod
    def viscosity_physical(self, velocity_spectral: Expression) -> Expression:
        """Return the viscosity of the stress at the mesh points."""

    def stress_spectral(self, velocity_spectral: Expression) -> Expression:
        """Return the stress in spectral space, times the filter unless it is None."""
        stress_spectral = ToSpectral(self.stress_physical(velocity_spectral))
        if self.filter_spectral is None:
            return stress_spectral
        return stress_spectral * self.filter_spectral

    @override
    def contribution(
        self, state: Mapping[str, Expression], time: Expression
    ) -> Expression:
        return Divergence(self.stress_spectral(state[self.velocity]))

    def _strain_rate_tensor_physical(self, velocity_spectral: Expression) -> Expression:
        return StrainRateTensorPhysical(velocity_spectral)


@dataclass(frozen=True, eq=False, kw_only=True)
class StressClosureSmagorinsky(StressClosure):
    r"""Smagorinsky's model, $-\partial_j \tau_{ij}$ with $\tau_{ij} = -2 \nu_t S_{ij}$.

    $\nu_t = (C_s \Delta)^2 \dot\gamma$, $C_s$ being ``coefficient`` and $\Delta$
    ``width``.
    """

    coefficient: float
    width: float

    @override
    def stress_physical(self, velocity_spectral: Expression) -> Expression:
        strain_physical = self._strain_rate_tensor_physical(velocity_spectral)
        return -SmagorinskyStressPhysical(strain_physical, self.coefficient, self.width)

    @override
    def viscosity_physical(self, velocity_spectral: Expression) -> Expression:
        strain_physical = self._strain_rate_tensor_physical(velocity_spectral)
        return SmagorinskyViscosityPhysical(
            strain_physical, self.coefficient, self.width
        )


@dataclass(frozen=True, eq=False, kw_only=True)
class StressClosureCarreau(StressClosure):
    r"""Carreau's law, $\partial_j \sigma_{ij}$ with $\sigma_{ij} = 2 \nu S_{ij}$.

    $\nu = (\nu_0 - \nu_\infty)(1 + (\lambda \dot\gamma)^2)^{(n-1)/2}$ is the excess
    over $\nu_\infty$, which ``Diffusion`` must carry: add it to the equation
    with $\nu_\infty$, or the molecular viscosity is missing.
    """

    zero_shear_viscosity: float
    infinite_shear_viscosity: float
    time_constant: float
    power_index: float

    @override
    def stress_physical(self, velocity_spectral: Expression) -> Expression:
        return CarreauStressPhysical(
            self._strain_rate_tensor_physical(velocity_spectral),
            self.zero_shear_viscosity,
            self.infinite_shear_viscosity,
            self.time_constant,
            self.power_index,
        )

    @override
    def viscosity_physical(self, velocity_spectral: Expression) -> Expression:
        return CarreauViscosityPhysical(
            self._strain_rate_tensor_physical(velocity_spectral),
            self.zero_shear_viscosity,
            self.infinite_shear_viscosity,
            self.time_constant,
            self.power_index,
        )
