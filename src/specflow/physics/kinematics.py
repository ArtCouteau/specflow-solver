"""Kinematics of a velocity: gradient, vorticity, strain rate, derivatives, CFL."""

from dataclasses import dataclass
from typing import override

from specflow.graph.expressions import Composite, Constant, Expression
from specflow.graph.requests import Coordinate, Diagnostic
from specflow.mesh import Mesh
from specflow.numerics.components import (
    ComponentSum,
    Contraction,
    Diagonal,
    OffDiagonal,
    SymmetricPart,
)
from specflow.numerics.elementwise import Absolute
from specflow.numerics.norms import RmsScalar
from specflow.numerics.reductions import Maximum
from specflow.numerics.spectral import Curl2D, Curl3D, Divergence, Gradient, ToPhysical


@dataclass(frozen=True)
class VelocityGradientPhysical(Composite):
    r"""The velocity gradient $\partial_j u_i$ at the mesh points, $j$ the last axis."""

    velocity_spectral: Expression

    @override
    def expand(self, mesh: Mesh) -> Expression:
        return ToPhysical(Gradient(self.velocity_spectral))


@dataclass(frozen=True)
class VorticitySpectral(Composite):
    r"""The vorticity: $\partial_x u_y - \partial_y u_x$ in 2D, a vector in 3D."""

    velocity_spectral: Expression

    @override
    def expand(self, mesh: Mesh) -> Expression:
        if mesh.dimension == 2:
            return Curl2D(self.velocity_spectral)
        if mesh.dimension == 3:
            return Curl3D(self.velocity_spectral)
        raise ValueError(f"vorticity needs a 2D or 3D mesh, got {mesh.dimension}D")


@dataclass(frozen=True)
class StrainRateTensorPhysical(Composite):
    r"""The strain rate $S_{ij} = \tfrac12 (\partial_j u_i + \partial_i u_j)$."""

    velocity_spectral: Expression

    @override
    def expand(self, mesh: Mesh) -> Expression:
        return ToPhysical(SymmetricPart(Gradient(self.velocity_spectral)))


@dataclass(frozen=True)
class StrainRatePhysical(Composite):
    r"""The strain rate $\dot\gamma = (2 S_{ij} S_{ij})^{1/2}$ at the mesh points."""

    strain_rate_tensor_physical: Expression

    @override
    def expand(self, mesh: Mesh) -> Expression:
        strain_physical = self.strain_rate_tensor_physical
        return (2 * Contraction(strain_physical, strain_physical)) ** 0.5


@dataclass(frozen=True)
class LongitudinalDerivativesPhysical(Composite):
    r"""The longitudinal derivatives $\partial_i u_i$ at the mesh points."""

    velocity_spectral: Expression

    @override
    def expand(self, mesh: Mesh) -> Expression:
        return ToPhysical(Diagonal(Gradient(self.velocity_spectral)))


@dataclass(frozen=True)
class TransverseDerivativesPhysical(Composite):
    r"""The transverse derivatives $\partial_j u_i$, $i \ne j$, at the mesh points."""

    velocity_spectral: Expression

    @override
    def expand(self, mesh: Mesh) -> Expression:
        return ToPhysical(OffDiagonal(Gradient(self.velocity_spectral)))


@dataclass(frozen=True)
class DivergenceRms(Composite):
    """The root mean square of the divergence of a spectral velocity."""

    velocity_spectral: Expression

    @override
    def expand(self, mesh: Mesh) -> Expression:
        return RmsScalar(Divergence(self.velocity_spectral))


@dataclass(frozen=True)
class CFLRate(Composite):
    r"""The rate $\max \sum_i |u_i| / h$ of a spectral velocity, $h$ the spacing."""

    velocity_spectral: Expression

    @override
    def expand(self, mesh: Mesh) -> Expression:
        speeds_physical = ComponentSum(Absolute(ToPhysical(self.velocity_spectral)))
        return Maximum(speeds_physical) / Constant(mesh.spacing)


@dataclass(frozen=True)
class CFLNumber(Diagnostic):
    r"""The CFL number $\Delta t \max \sum_i |u_i| / h$ at a 0-D time step."""

    velocity_spectral: Expression
    time_step: Expression

    @override
    def expand(self, mesh: Mesh) -> Expression:
        return self.time_step * CFLRate(self.velocity_spectral)

    @override
    def label(self) -> str:
        return r"$\mathrm{CFL}$"

    @override
    def coordinates(self, mesh: Mesh) -> tuple[Coordinate, ...]:
        return ()


@dataclass(frozen=True)
class DiffusionRate(Composite):
    r"""The rate $\max D / h^2$ of a diffusivity, a field or a `Constant`.

    A `Constant` is its own maximum, so it is divided without a reduction.
    """

    diffusivity_physical: Expression

    @override
    def expand(self, mesh: Mesh) -> Expression:
        spacing_squared = Constant(mesh.spacing**2)
        if isinstance(self.diffusivity_physical, Constant):
            return self.diffusivity_physical / spacing_squared
        return Maximum(self.diffusivity_physical) / spacing_squared


@dataclass(frozen=True)
class DiffusionNumber(Diagnostic):
    r"""The diffusion number $\Delta t \max D / h^2$ at a 0-D time step."""

    diffusivity_physical: Expression
    time_step: Expression

    @override
    def expand(self, mesh: Mesh) -> Expression:
        return self.time_step * DiffusionRate(self.diffusivity_physical)

    @override
    def label(self) -> str:
        return r"$\mathrm{D}$"

    @override
    def coordinates(self, mesh: Mesh) -> tuple[Coordinate, ...]:
        return ()
