"""The residual stress of a filter and the formulas of the stress closures."""

from dataclasses import dataclass
from typing import override

from specflow.graph.expressions import Composite, Expression
from specflow.mesh import Mesh
from specflow.numerics.components import Contraction, Outer
from specflow.numerics.spectral import ToPhysical, ToSpectral
from specflow.physics.kinematics import StrainRatePhysical


@dataclass(frozen=True)
class SmagorinskyViscosityPhysical(Composite):
    r"""Smagorinsky's eddy viscosity $\nu_t = (C_s \Delta)^2 \dot\gamma$.

    $C_s$ is ``coefficient`` and $\Delta$ is ``width``.

    ``strain_rate_tensor_physical`` is the strain rate $S_{ij}$ at the mesh points.
    """

    strain_rate_tensor_physical: Expression
    coefficient: float
    width: float

    @override
    def expand(self, mesh: Mesh) -> Expression:
        strain_physical = self.strain_rate_tensor_physical
        factor = (self.coefficient * self.width) ** 2
        return factor * StrainRatePhysical(strain_physical)


@dataclass(frozen=True)
class SmagorinskyStressPhysical(Composite):
    r"""Smagorinsky's residual stress $\tau_{ij} = -2 \nu_t S_{ij}$.

    The momentum equation holds $-\partial_j \tau_{ij}$.

    ``strain_rate_tensor_physical`` is the strain rate $S_{ij}$ at the mesh points.
    """

    strain_rate_tensor_physical: Expression
    coefficient: float
    width: float

    @override
    def expand(self, mesh: Mesh) -> Expression:
        strain_physical = self.strain_rate_tensor_physical
        viscosity_physical = SmagorinskyViscosityPhysical(
            strain_physical, self.coefficient, self.width
        )
        return -2 * (viscosity_physical * strain_physical)


@dataclass(frozen=True)
class ResidualStressPhysical(Composite):
    r"""The residual stress $\tau_{ij} = \overline{u_i u_j} - \bar u_i \bar u_j$.

    $\bar f$ is $f$ times ``filter_spectral`` in spectral space, and the product
    $u_i u_j$ is formed at the mesh points, so it aliases unless the filter drops
    the modes its aliases land on.
    """

    velocity_spectral: Expression
    filter_spectral: Expression

    @override
    def expand(self, mesh: Mesh) -> Expression:
        velocity_physical = ToPhysical(self.velocity_spectral)
        product_spectral = ToSpectral(Outer(velocity_physical, velocity_physical))
        filtered_product_physical = ToPhysical(product_spectral * self.filter_spectral)
        filtered_physical = ToPhysical(self.velocity_spectral * self.filter_spectral)
        return filtered_product_physical - Outer(filtered_physical, filtered_physical)


@dataclass(frozen=True)
class ResidualDissipationPhysical(Composite):
    r"""The residual dissipation $-\tau_{ij} S_{ij}$ of a residual stress.

    ``strain_rate_tensor_physical`` is the strain rate $S_{ij}$ at the mesh points.
    """

    residual_stress_physical: Expression
    strain_rate_tensor_physical: Expression

    @override
    def expand(self, mesh: Mesh) -> Expression:
        strain_physical = self.strain_rate_tensor_physical
        return -Contraction(self.residual_stress_physical, strain_physical)


@dataclass(frozen=True)
class CarreauViscosityPhysical(Composite):
    r"""Carreau's excess viscosity over its infinite-shear value.

    It is $(\nu_0 - \nu_\infty)(1 + (\lambda \dot\gamma)^2)^{(n-1)/2}$.
    $\nu_0$ is ``zero_shear_viscosity``, $\nu_\infty$ ``infinite_shear_viscosity``,
    $\lambda$ ``time_constant`` and $n$ ``power_index``. Only the excess over
    $\nu_\infty$ is here: ``Diffusion`` carries $\nu_\infty$, which IFRK4
    integrates exactly, and a case must add it back.

    ``strain_rate_tensor_physical`` is the strain rate $S_{ij}$ at the mesh points.
    """

    strain_rate_tensor_physical: Expression
    zero_shear_viscosity: float
    infinite_shear_viscosity: float
    time_constant: float
    power_index: float

    @override
    def expand(self, mesh: Mesh) -> Expression:
        strain_physical = self.strain_rate_tensor_physical
        rate_physical = self.time_constant * StrainRatePhysical(strain_physical)
        base = 1 + rate_physical**2
        excess = self.zero_shear_viscosity - self.infinite_shear_viscosity
        return excess * base ** ((self.power_index - 1) / 2)


@dataclass(frozen=True)
class CarreauStressPhysical(Composite):
    r"""Carreau's viscous stress $\sigma_{ij} = 2 \nu S_{ij}$ of the excess viscosity.

    The fields are those of ``CarreauViscosityPhysical``, and so is the split of
    $\nu_\infty$ into ``Diffusion``.

    ``strain_rate_tensor_physical`` is the strain rate $S_{ij}$ at the mesh points.
    """

    strain_rate_tensor_physical: Expression
    zero_shear_viscosity: float
    infinite_shear_viscosity: float
    time_constant: float
    power_index: float

    @override
    def expand(self, mesh: Mesh) -> Expression:
        strain_physical = self.strain_rate_tensor_physical
        viscosity_physical = CarreauViscosityPhysical(
            strain_physical,
            self.zero_shear_viscosity,
            self.infinite_shear_viscosity,
            self.time_constant,
            self.power_index,
        )
        return 2 * (viscosity_physical * strain_physical)


@dataclass(frozen=True)
class ResolvedDissipationPhysical(Composite):
    r"""The resolved dissipation $\sigma_{ij} S_{ij}$ of a viscous stress.

    ``strain_rate_tensor_physical`` is the strain rate $S_{ij}$ at the mesh points.
    """

    viscous_stress_physical: Expression
    strain_rate_tensor_physical: Expression

    @override
    def expand(self, mesh: Mesh) -> Expression:
        strain_physical = self.strain_rate_tensor_physical
        return Contraction(self.viscous_stress_physical, strain_physical)
