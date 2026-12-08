"""Spectral operations: transforms, derivatives, projection, masks and planes."""

from dataclasses import dataclass
from typing import override

import torch

from specflow.graph.expressions import Expression, Operation
from specflow.mesh import Mesh
from specflow.numerics.component_axes import (
    cross_product_2d,
    cross_product_3d,
    contract_components,
)


@dataclass(frozen=True)
class ToPhysical(Operation):
    """A spectral field at the mesh points."""

    field_spectral: Expression

    @override
    def compute(self, mesh: Mesh, field_spectral: torch.Tensor) -> torch.Tensor:
        return mesh.decomposition.to_physical(field_spectral)


@dataclass(frozen=True)
class ToSpectral(Operation):
    """The Fourier coefficients of a field at the mesh points."""

    field_physical: Expression

    @override
    def compute(self, mesh: Mesh, field_physical: torch.Tensor) -> torch.Tensor:
        return mesh.decomposition.to_spectral(field_physical)


@dataclass(frozen=True)
class Gradient(Operation):
    r"""The gradient $\partial_j f_i$ of a spectral field, $j$ the last component."""

    field_spectral: Expression

    @override
    def compute(self, mesh: Mesh, field_spectral: torch.Tensor) -> torch.Tensor:
        derivative_axis = -mesh.dimension - 1
        gradient_spectral = (
            field_spectral.unsqueeze(derivative_axis) * mesh.derivative_wavenumbers
        )
        return gradient_spectral.mul_(1j)


@dataclass(frozen=True)
class Divergence(Operation):
    """The divergence of a spectral field, contracting its last component axis."""

    field_spectral: Expression

    @override
    def compute(self, mesh: Mesh, field_spectral: torch.Tensor) -> torch.Tensor:
        divergence_spectral = contract_components(
            field_spectral, mesh.derivative_wavenumbers, mesh.dimension
        )
        return divergence_spectral.mul_(1j)


@dataclass(frozen=True)
class Laplacian(Operation):
    """The Laplacian of a spectral field, componentwise."""

    field_spectral: Expression

    @override
    def compute(self, mesh: Mesh, field_spectral: torch.Tensor) -> torch.Tensor:
        return (field_spectral * mesh.wavenumbers_squared).neg_()


@dataclass(frozen=True)
class Curl2D(Operation):
    r"""The scalar curl $\partial_x f_y - \partial_y f_x$ of a 2D spectral field."""

    field_spectral: Expression

    @override
    def compute(self, mesh: Mesh, field_spectral: torch.Tensor) -> torch.Tensor:
        if mesh.dimension != 2:
            raise ValueError(f"Curl2D needs a 2D mesh, got {mesh.dimension}D")
        return cross_product_2d(mesh.derivative_wavenumbers, field_spectral).mul_(1j)


@dataclass(frozen=True)
class Curl3D(Operation):
    """The curl of a 3D spectral vector field."""

    field_spectral: Expression

    @override
    def compute(self, mesh: Mesh, field_spectral: torch.Tensor) -> torch.Tensor:
        if mesh.dimension != 3:
            raise ValueError(f"Curl3D needs a 3D mesh, got {mesh.dimension}D")
        return cross_product_3d(mesh.derivative_wavenumbers, field_spectral).mul_(1j)


@dataclass(frozen=True)
class Project(Operation):
    r"""The divergence-free part $f_i - \kappa_i \kappa_j f_j / \kappa^2$ of a field."""

    field_spectral: Expression

    @override
    def compute(self, mesh: Mesh, field_spectral: torch.Tensor) -> torch.Tensor:
        derivative_wavenumbers = mesh.derivative_wavenumbers
        coefficient_spectral = contract_components(
            derivative_wavenumbers, field_spectral, mesh.dimension
        ).mul_(mesh.inverse_wavenumbers_squared)
        longitudinal_spectral = (
            coefficient_spectral.unsqueeze(-mesh.dimension - 1) * derivative_wavenumbers
        )
        return longitudinal_spectral.neg_().add_(field_spectral)


@dataclass(frozen=True)
class RemoveMean(Operation):
    """A spectral field with its mean mode zeroed."""

    field_spectral: Expression

    @override
    def compute(self, mesh: Mesh, field_spectral: torch.Tensor) -> torch.Tensor:
        return field_spectral * (mesh.wavenumbers_squared != 0)


@dataclass(frozen=True)
class WavenumbersSquared(Operation):
    r"""The squared wavenumber $\kappa^2$ of each local wavenumber."""

    @override
    def compute(self, mesh: Mesh) -> torch.Tensor:
        return mesh.wavenumbers_squared


@dataclass(frozen=True)
class ParsevalWeights(Operation):
    """The Parseval weight of each local wavenumber, as ``Mesh.parseval_weights``."""

    @override
    def compute(self, mesh: Mesh) -> torch.Tensor:
        return mesh.parseval_weights


@dataclass(frozen=True)
class SphericalMask(Operation):
    """The mask of the local wavenumbers with $|n| < r$, $r$ being ``radius``."""

    radius: float

    @override
    def compute(self, mesh: Mesh) -> torch.Tensor:
        integers = mesh.integer_wavenumbers.to(mesh.dtype)
        integers_squared = integers.square_().sum(dim=0)
        return (integers_squared < self.radius**2).to(mesh.dtype)


@dataclass(frozen=True)
class Plane(Operation):
    """A copy of the plane at ``index`` along a spatial axis of a 3D field."""

    field_physical: Expression
    axis: int = -1
    index: int = 0

    @override
    def compute(self, mesh: Mesh, field_physical: torch.Tensor) -> torch.Tensor:
        if mesh.dimension != 3:
            raise ValueError(f"plane needs a 3D mesh, got {mesh.dimension}D")
        return mesh.decomposition.gather_plane(
            field_physical, axis=self.axis, index=self.index
        )
