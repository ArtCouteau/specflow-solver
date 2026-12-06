r"""Operations on fields: elementwise, over component axes and in spectral space.

Fields follow the layout of the mesh: the spatial axes last, component axes just
before them, leading axes free. An operation over component axes contracts or keeps
the last component axes, $j$ the last; a spectral operation goes through the mesh and
its decomposition. The physics-free composites ``SymmetricPart`` and
``AntisymmetricPart`` split a tensor field.
"""

import math
from dataclasses import dataclass
from typing import override

import torch

from specflow.graph.expressions import Composite, Expression, Operation
from specflow.mesh import Mesh


@dataclass(frozen=True)
class Exp(Operation):
    """The exponential $e^x$."""

    x: Expression

    @override
    def compute(self, mesh: Mesh, x: torch.Tensor) -> torch.Tensor:
        return torch.exp(x)


@dataclass(frozen=True)
class Absolute(Operation):
    """The magnitude $|x|$."""

    x: Expression

    @override
    def compute(self, mesh: Mesh, x: torch.Tensor) -> torch.Tensor:
        return x.abs()


@dataclass(frozen=True)
class SquaredMagnitude(Operation):
    """The squared magnitude $|x|^2$, real."""

    x: Expression

    @override
    def compute(self, mesh: Mesh, x: torch.Tensor) -> torch.Tensor:
        return x.abs().square_()


@dataclass(frozen=True)
class Conjugate(Operation):
    """The complex conjugate $x^*$."""

    x: Expression

    @override
    def compute(self, mesh: Mesh, x: torch.Tensor) -> torch.Tensor:
        return x.conj_physical()


@dataclass(frozen=True)
class RealPart(Operation):
    r"""The real part $\mathrm{Re}(x)$."""

    x: Expression

    @override
    def compute(self, mesh: Mesh, x: torch.Tensor) -> torch.Tensor:
        return x.real


@dataclass(frozen=True)
class InfiniteUnlessPositive(Operation):
    """A value, infinite wherever its reference is not positive."""

    value: Expression
    reference: Expression

    @override
    def compute(
        self, mesh: Mesh, value: torch.Tensor, reference: torch.Tensor
    ) -> torch.Tensor:
        return value.masked_fill(reference <= 0, math.inf)


@dataclass(frozen=True)
class Inner(Operation):
    """The contraction $a_i b_i$ of the last component axes of two fields."""

    a: Expression
    b: Expression

    @override
    def compute(self, mesh: Mesh, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return _inner(a, b, mesh.dimension)


@dataclass(frozen=True)
class Outer(Operation):
    """The tensor field $a_i b_j$, with $i$ on the first component axis."""

    a: Expression
    b: Expression

    @override
    def compute(self, mesh: Mesh, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        d = mesh.dimension
        return a.unsqueeze(-d - 1) * b.unsqueeze(-d - 2)


@dataclass(frozen=True)
class Contraction(Operation):
    """The double contraction $a_{ij} b_{ij}$ of two tensor fields."""

    a: Expression
    b: Expression

    @override
    def compute(self, mesh: Mesh, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        d = mesh.dimension
        return (a * b).sum(dim=(-d - 2, -d - 1))


@dataclass(frozen=True)
class Transpose(Operation):
    """The tensor field $t_{ji}$, its two component axes swapped."""

    t: Expression

    @override
    def compute(self, mesh: Mesh, t: torch.Tensor) -> torch.Tensor:
        d = mesh.dimension
        return t.transpose(-d - 2, -d - 1)


@dataclass(frozen=True)
class Diagonal(Operation):
    """The diagonal $t_{ii}$ of a tensor field, one component per $i$, no sum."""

    t: Expression

    @override
    def compute(self, mesh: Mesh, t: torch.Tensor) -> torch.Tensor:
        d = mesh.dimension
        return t.diagonal(0, -d - 2, -d - 1).movedim(-1, -d - 1)


@dataclass(frozen=True)
class OffDiagonal(Operation):
    r"""The values $t_{ij}$ with $i \ne j$ of a tensor field.

    They lie on one component axis of size $d (d - 1)$, in row-major order of
    $(i, j)$.
    """

    t: Expression

    @override
    def compute(self, mesh: Mesh, t: torch.Tensor) -> torch.Tensor:
        d = mesh.dimension
        pairs = [i * d + j for i in range(d) for j in range(d) if i != j]
        index = torch.tensor(pairs, device=t.device)
        return t.flatten(-d - 2, -d - 1).index_select(-d - 1, index)


@dataclass(frozen=True)
class ComponentSum(Operation):
    """The sum $f_i$ over the last component axis."""

    f: Expression

    @override
    def compute(self, mesh: Mesh, f: torch.Tensor) -> torch.Tensor:
        return f.sum(dim=-mesh.dimension - 1)


@dataclass(frozen=True)
class NewComponentAxis(Operation):
    """The field with a component axis of size 1 inserted before its spatial axes.

    It broadcasts a scalar field over the components of a vector field.
    """

    f: Expression

    @override
    def compute(self, mesh: Mesh, f: torch.Tensor) -> torch.Tensor:
        return f.unsqueeze(-mesh.dimension - 1)


@dataclass(frozen=True)
class SquaredNorm(Operation):
    """The squared norm $|f_i|^2$, summed over the last component axis."""

    f: Expression

    @override
    def compute(self, mesh: Mesh, f: torch.Tensor) -> torch.Tensor:
        return f.abs().square_().sum(dim=-mesh.dimension - 1)


@dataclass(frozen=True)
class RealInner(Operation):
    r"""The real inner product $\mathrm{Re}(a_i^* b_i)$ of two vector fields."""

    a: Expression
    b: Expression

    @override
    def compute(self, mesh: Mesh, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return torch.mul(a.conj(), b).real.sum(dim=-mesh.dimension - 1)


@dataclass(frozen=True)
class Cross2D(Operation):
    """The scalar $a_x b_y - a_y b_x$ of two 2D vector fields."""

    a: Expression
    b: Expression

    @override
    def compute(self, mesh: Mesh, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return _cross_2d(a, b)


@dataclass(frozen=True)
class Cross3D(Operation):
    """The cross product of two 3D vector fields."""

    a: Expression
    b: Expression

    @override
    def compute(self, mesh: Mesh, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return _cross_3d(a, b)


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
        divergence_spectral = _inner(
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
    r"""The scalar curl $\partial_x f_y - \partial_y f_x$ of a 2D spectral field.

    It raises a ``ValueError`` on a mesh that is not 2D.
    """

    field_spectral: Expression

    @override
    def compute(self, mesh: Mesh, field_spectral: torch.Tensor) -> torch.Tensor:
        if mesh.dimension != 2:
            raise ValueError(f"Curl2D needs a 2D mesh, got {mesh.dimension}D")
        return _cross_2d(mesh.derivative_wavenumbers, field_spectral).mul_(1j)


@dataclass(frozen=True)
class Curl3D(Operation):
    """The curl of a 3D spectral vector field.

    It raises a ``ValueError`` on a mesh that is not 3D.
    """

    field_spectral: Expression

    @override
    def compute(self, mesh: Mesh, field_spectral: torch.Tensor) -> torch.Tensor:
        if mesh.dimension != 3:
            raise ValueError(f"Curl3D needs a 3D mesh, got {mesh.dimension}D")
        return _cross_3d(mesh.derivative_wavenumbers, field_spectral).mul_(1j)


@dataclass(frozen=True)
class Project(Operation):
    r"""The divergence-free part $f_i - \kappa_i \kappa_j f_j / \kappa^2$ of a field.

    The field is a spectral vector field, and the projection is built on the
    derivative wavenumbers, so that ``Divergence`` of the result is zero.
    """

    field_spectral: Expression

    @override
    def compute(self, mesh: Mesh, field_spectral: torch.Tensor) -> torch.Tensor:
        derivative_wavenumbers = mesh.derivative_wavenumbers
        coefficient_spectral = _inner(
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
    """The mask of the local wavenumbers with $|n| < r$, $r$ being ``radius``.

    It is 1 inside and 0 outside, in the mesh's dtype.
    """

    radius: float

    @override
    def compute(self, mesh: Mesh) -> torch.Tensor:
        integers = mesh.integer_wavenumbers.to(mesh.dtype)
        integers_squared = integers.square_().sum(dim=0)
        return (integers_squared < self.radius**2).to(mesh.dtype)


@dataclass(frozen=True)
class Plane(Operation):
    """A copy of the plane at ``index`` along a spatial axis of a 3D field.

    ``axis`` counts the spatial axes. The leading and component axes are kept, and the
    copy holds only the plane, complete on rank 0, so that it does not keep the whole
    field alive. It raises a ``ValueError`` on a mesh that is not 3D.
    """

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


@dataclass(frozen=True)
class SymmetricPart(Composite):
    r"""The symmetric part $\tfrac12 (t_{ij} + t_{ji})$ of a tensor field."""

    t: Expression

    @override
    def expand(self, mesh: Mesh) -> Expression:
        return 0.5 * (self.t + Transpose(self.t))


@dataclass(frozen=True)
class AntisymmetricPart(Composite):
    r"""The antisymmetric part $\tfrac12 (t_{ij} - t_{ji})$ of a tensor field."""

    t: Expression

    @override
    def expand(self, mesh: Mesh) -> Expression:
        return 0.5 * (self.t - Transpose(self.t))


def _inner(a: torch.Tensor, b: torch.Tensor, dimension: int) -> torch.Tensor:
    return (a * b).sum(dim=-dimension - 1)


def _cross_2d(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return a[..., 0, :, :] * b[..., 1, :, :] - a[..., 1, :, :] * b[..., 0, :, :]


def _cross_3d(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    a_x, a_y, a_z = a.unbind(dim=-4)
    b_x, b_y, b_z = b.unbind(dim=-4)
    return torch.stack(
        [a_y * b_z - a_z * b_y, a_z * b_x - a_x * b_z, a_x * b_y - a_y * b_x], dim=-4
    )
