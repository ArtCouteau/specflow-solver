"""Operations over the component axes of a field."""

from dataclasses import dataclass
from typing import override

import torch

from specflow.graph.expressions import Composite, Expression, Operation
from specflow.mesh import Mesh


@dataclass(frozen=True)
class Inner(Operation):
    """The contraction $a_i b_i$ of the last component axes of two fields."""

    a: Expression
    b: Expression

    @override
    def compute(self, mesh: Mesh, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return contract_components(a, b, mesh.dimension)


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
    r"""The values $t_{ij}$ with $i \ne j$ of a tensor field."""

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
class SquaredNormVector(Operation):
    """The squared norm $|f_i|^2$ of a vector field, summed over its component axis."""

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
        return cross_product_2d(a, b)


@dataclass(frozen=True)
class Cross3D(Operation):
    """The cross product of two 3D vector fields."""

    a: Expression
    b: Expression

    @override
    def compute(self, mesh: Mesh, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return cross_product_3d(a, b)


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


def contract_components(
    a: torch.Tensor, b: torch.Tensor, dimension: int
) -> torch.Tensor:
    """The sum of the product $a b$ over the last component axis."""
    return (a * b).sum(dim=-dimension - 1)


def cross_product_2d(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """The scalar cross product of two 2D vector fields."""
    return a[..., 0, :, :] * b[..., 1, :, :] - a[..., 1, :, :] * b[..., 0, :, :]


def cross_product_3d(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """The cross product of two 3D vector fields."""
    a_x, a_y, a_z = a.unbind(dim=-4)
    b_x, b_y, b_z = b.unbind(dim=-4)
    return torch.stack(
        [a_y * b_z - a_z * b_y, a_z * b_x - a_x * b_z, a_x * b_y - a_y * b_x], dim=-4
    )
