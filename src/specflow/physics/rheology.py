"""The formulas of the stress closures, pointwise in the velocity gradient."""

from dataclasses import dataclass
from typing import override

from specflow.graph.expressions import Composite, Expression
from specflow.mesh import Mesh
from specflow.numerics.components import Contraction
from specflow.physics.kinematics import StrainRatePhysical, StrainRateTensorPhysical


@dataclass(frozen=True)
class SmagorinskyViscosityPhysical(Composite):
    r"""Smagorinsky's eddy viscosity $\nu_t = (C_s \Delta)^2 \dot\gamma$.

    $C_s$ is ``coefficient`` and $\Delta$ is ``width``.
    """

    velocity_gradient_physical: Expression
    coefficient: float
    width: float

    @override
    def expand(self, mesh: Mesh) -> Expression:
        strain_physical = StrainRateTensorPhysical(self.velocity_gradient_physical)
        factor = (self.coefficient * self.width) ** 2
        return factor * StrainRatePhysical(strain_physical)


@dataclass(frozen=True)
class SmagorinskyStressPhysical(Composite):
    r"""Smagorinsky's residual stress $\tau_{ij} = -2 \nu_t S_{ij}$.

    The momentum equation holds $-\partial_j \tau_{ij}$.
    """

    velocity_gradient_physical: Expression
    coefficient: float
    width: float

    @override
    def expand(self, mesh: Mesh) -> Expression:
        gradient_physical = self.velocity_gradient_physical
        viscosity_physical = SmagorinskyViscosityPhysical(
            gradient_physical, self.coefficient, self.width
        )
        strain_physical = StrainRateTensorPhysical(gradient_physical)
        return -2 * (viscosity_physical * strain_physical)


@dataclass(frozen=True)
class ResidualDissipationPhysical(Composite):
    r"""The residual dissipation $-\tau_{ij} S_{ij}$ of a residual stress."""

    residual_stress_physical: Expression
    velocity_gradient_physical: Expression

    @override
    def expand(self, mesh: Mesh) -> Expression:
        strain_physical = StrainRateTensorPhysical(self.velocity_gradient_physical)
        return -Contraction(self.residual_stress_physical, strain_physical)
