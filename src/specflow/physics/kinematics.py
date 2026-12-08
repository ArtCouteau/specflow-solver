"""Kinematics of a spectral velocity: its gradient, vorticity and derivatives.

Each physical field is built at the mesh points, for the moments and histograms of
``numerics.distributions``, and each spectral field, such as the vorticity, for the
operations of ``numerics.operations``. The divergence rms is a Parseval sum; it reduces
the spatial axes and keeps the leading axes.
"""

from dataclasses import dataclass
from typing import override

from specflow.graph.expressions import Composite, Expression
from specflow.mesh import Mesh
from specflow.numerics.averages import RmsScalar
from specflow.numerics.operations import (
    Curl2D,
    Curl3D,
    Diagonal,
    Divergence,
    Gradient,
    OffDiagonal,
    SymmetricPart,
    ToPhysical,
)


@dataclass(frozen=True)
class VelocityGradientPhysical(Composite):
    r"""The velocity gradient $\partial_j u_i$ at the mesh points, $j$ the last axis."""

    velocity_spectral: Expression

    @override
    def expand(self, mesh: Mesh) -> Expression:
        return ToPhysical(Gradient(self.velocity_spectral))


@dataclass(frozen=True)
class VorticitySpectral(Composite):
    r"""The vorticity: $\partial_x u_y - \partial_y u_x$ in 2D, a vector in 3D.

    Its expansion raises a ``ValueError`` on a 1D mesh.
    """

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
    r"""The strain rate $S_{ij} = \tfrac12 (\partial_j u_i + \partial_i u_j)$.

    It is the symmetric part of the velocity gradient at the mesh points.
    """

    velocity_gradient_physical: Expression

    @override
    def expand(self, mesh: Mesh) -> Expression:
        return SymmetricPart(self.velocity_gradient_physical)


@dataclass(frozen=True)
class LongitudinalDerivativesPhysical(Composite):
    r"""The longitudinal derivatives $\partial_i u_i$ at the mesh points.

    There is no sum over $i$: the component axis holds one derivative per component.
    """

    velocity_spectral: Expression

    @override
    def expand(self, mesh: Mesh) -> Expression:
        return ToPhysical(Diagonal(Gradient(self.velocity_spectral)))


@dataclass(frozen=True)
class TransverseDerivativesPhysical(Composite):
    r"""The transverse derivatives $\partial_j u_i$, $i \ne j$, at the mesh points.

    The pairs lie on one component axis of size $d (d - 1)$, in row-major order of
    $(i, j)$.
    """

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
