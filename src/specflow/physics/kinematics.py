"""Kinematics of a spectral velocity: its gradient, vorticity and derivatives.

Each physical field is built at the mesh points, for the moments and histograms of
``numerics.distributions``, and each spectral field, such as the vorticity, for the
operators of ``numerics.operators``. The divergence rms is a Parseval sum; it reduces
the spatial axes and keeps the leading axes.
"""

from dataclasses import dataclass
from typing import override

import torch

from specflow.expressions import Composite, Expression
from specflow.mesh import Mesh
from specflow.numerics.averages import Rms, rms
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


def divergence_rms(mesh: Mesh, velocity_spectral: torch.Tensor) -> torch.Tensor:
    """Return the root mean square of the divergence."""
    return rms(mesh, mesh.divergence(velocity_spectral))


def velocity_gradient_spectral(
    mesh: Mesh, velocity_spectral: torch.Tensor
) -> torch.Tensor:
    r"""Return the velocity gradient $\partial_j u_i$, $j$ the last component axis."""
    return mesh.gradient(velocity_spectral)


def vorticity_spectral(mesh: Mesh, velocity_spectral: torch.Tensor) -> torch.Tensor:
    r"""Return the vorticity: $\partial_x u_y - \partial_y u_x$ in 2D, a vector in 3D.

    It raises a ``ValueError`` on a 1D mesh.
    """
    if mesh.dimension == 2:
        return mesh.curl_2d(velocity_spectral)
    if mesh.dimension == 3:
        return mesh.curl_3d(velocity_spectral)
    raise ValueError(f"vorticity needs a 2D or 3D mesh, got {mesh.dimension}D")


def longitudinal_derivatives_physical(
    mesh: Mesh, velocity_spectral: torch.Tensor
) -> torch.Tensor:
    r"""Return the longitudinal derivatives $\partial_i u_i$ at the mesh points.

    There is no sum over $i$: the component axis holds one derivative per component.
    """
    derivatives_spectral = velocity_spectral * mesh.derivative_wavenumbers
    return mesh.decomposition.to_physical(derivatives_spectral.mul_(1j))


def transverse_derivatives_physical(
    mesh: Mesh, velocity_spectral: torch.Tensor
) -> torch.Tensor:
    r"""Return the transverse derivatives $\partial_j u_i$ at the mesh points.

    The pairs $i \ne j$ lie on one component axis of size $d (d - 1)$, in row-major
    order of $(i, j)$.
    """
    d = mesh.dimension
    gradient_spectral = mesh.gradient(velocity_spectral).flatten(-d - 2, -d - 1)
    pairs = [i * d + j for i in range(d) for j in range(d) if i != j]
    index = torch.tensor(pairs, device=gradient_spectral.device)
    off_diagonal_spectral = gradient_spectral.index_select(-d - 1, index)
    return mesh.decomposition.to_physical(off_diagonal_spectral)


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
        return Rms(Divergence(self.velocity_spectral))
