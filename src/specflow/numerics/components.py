"""Operations over the component axes of a field."""

from dataclasses import dataclass
from typing import override

import torch

from specflow.graph.expressions import (
    Component,
    Composite,
    Expression,
    Multiply,
    Operation,
    Stack,
    StructuralOperation,
    total,
)
from specflow.graph.requests import Coordinate
from specflow.mesh import Mesh
from specflow.numerics.elementwise import Conjugate, RealPart, SquaredNormScalar


@dataclass(frozen=True)
class Inner(Composite):
    """The contraction $a_i b_i$ of the last component axes of two fields."""

    a: Expression
    b: Expression

    @override
    def expand(self, mesh: Mesh) -> Expression:
        return total(
            [
                Multiply(Component(self.a, (i,)), Component(self.b, (i,)))
                for i in range(mesh.dimension)
            ]
        )


@dataclass(frozen=True)
class Outer(StructuralOperation):
    """The tensor field $a_i b_j$, with $i$ on the first component axis."""

    a: Expression
    b: Expression

    @override
    def component(self, index: tuple[int, ...], mesh: Mesh) -> Expression:
        return Multiply(Component(self.a, index[:-1]), Component(self.b, index[-1:]))

    @override
    def axes(self, operands: tuple[int, ...]) -> int:
        return sum(max(axes, 1) for axes in operands)

    @override
    def compute(self, mesh: Mesh, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        d = mesh.dimension
        return a.unsqueeze(-d - 1) * b.unsqueeze(-d - 2)


@dataclass(frozen=True)
class Contraction(Composite):
    """The double contraction $a_{ij} b_{ij}$ of two tensor fields."""

    a: Expression
    b: Expression

    @override
    def expand(self, mesh: Mesh) -> Expression:
        d = mesh.dimension
        return total(
            [
                Multiply(Component(self.a, (i, j)), Component(self.b, (i, j)))
                for i in range(d)
                for j in range(d)
            ]
        )


@dataclass(frozen=True)
class Transpose(StructuralOperation):
    """The tensor field $t_{ji}$, its two component axes swapped."""

    t: Expression

    @override
    def component(self, index: tuple[int, ...], mesh: Mesh) -> Expression:
        if len(index) == 1:
            row = (Component(self.t, (index[0], j)) for j in range(mesh.dimension))
            return Stack(tuple(row))
        return Component(self.t, (*index[:-2], index[-1], index[-2]))

    @override
    def axes(self, operands: tuple[int, ...]) -> int:
        return max(2, *operands)

    @override
    def compute(self, mesh: Mesh, t: torch.Tensor) -> torch.Tensor:
        d = mesh.dimension
        return t.transpose(-d - 2, -d - 1)


@dataclass(frozen=True)
class Diagonal(Composite):
    """The diagonal $t_{ii}$ of a tensor field, one component per $i$, no sum."""

    t: Expression

    @override
    def expand(self, mesh: Mesh) -> Expression:
        return Stack(tuple(Component(self.t, (i, i)) for i in range(mesh.dimension)))


@dataclass(frozen=True)
class OffDiagonal(Composite):
    r"""The values $t_{ij}$ with $i \ne j$ of a tensor field."""

    t: Expression

    @override
    def expand(self, mesh: Mesh) -> Expression:
        d = mesh.dimension
        if d == 1:
            return NoComponents(Component(self.t, (0, 0)))
        return Stack(
            tuple(
                Component(self.t, (i, j)) for i in range(d) for j in range(d) if i != j
            )
        )


def symmetric_pairs(dimension: int) -> tuple[tuple[int, int], ...]:
    """Return the index pairs $(i, j)$ of a symmetric tensor: $i = j$, then $i < j$."""
    diagonal = tuple((i, i) for i in range(dimension))
    upper = tuple((i, j) for i in range(dimension) for j in range(i + 1, dimension))
    return diagonal + upper


def symmetric_coordinate(dimension: int) -> Coordinate:
    """Return the coordinate of the independent components of a symmetric tensor."""
    names = tuple("xyz"[i] + "xyz"[j] for i, j in symmetric_pairs(dimension))
    return Coordinate("component", "$ij$", names)


@dataclass(frozen=True)
class SymmetricComponents(Composite):
    """The components of a symmetric tensor field at `symmetric_pairs`, on one axis."""

    t: Expression

    @override
    def expand(self, mesh: Mesh) -> Expression:
        pairs = symmetric_pairs(mesh.dimension)
        return Stack(tuple(Component(self.t, pair) for pair in pairs))


@dataclass(frozen=True)
class NoComponents(Operation):
    """The field with an empty last component axis, shaped as the scalar ``like``."""

    like: Expression

    @override
    def compute(self, mesh: Mesh, like: torch.Tensor) -> torch.Tensor:
        d = mesh.dimension
        return like.new_empty((*like.shape[:-d], 0, *like.shape[-d:]))


@dataclass(frozen=True)
class ComponentSum(Composite):
    """The sum $f_i$ over the last component axis."""

    f: Expression

    @override
    def expand(self, mesh: Mesh) -> Expression:
        return total([Component(self.f, (i,)) for i in range(mesh.dimension)])


@dataclass(frozen=True)
class SquaredNormVector(Composite):
    """The squared norm $|f_i|^2$ of a vector field, summed over its component axis."""

    f: Expression

    @override
    def expand(self, mesh: Mesh) -> Expression:
        return total(
            [SquaredNormScalar(Component(self.f, (i,))) for i in range(mesh.dimension)]
        )


@dataclass(frozen=True)
class RealInner(Composite):
    r"""The real inner product $\mathrm{Re}(a_i^* b_i)$ of two vector fields."""

    a: Expression
    b: Expression

    @override
    def expand(self, mesh: Mesh) -> Expression:
        return RealPart(Inner(Conjugate(self.a), self.b))


@dataclass(frozen=True)
class Cross2D(Operation):
    """The scalar $a_x b_y - a_y b_x$ of two 2D vector fields."""

    a: Expression
    b: Expression

    @override
    def compute(self, mesh: Mesh, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return a[..., 0, :, :] * b[..., 1, :, :] - a[..., 1, :, :] * b[..., 0, :, :]


@dataclass(frozen=True)
class Cross3D(StructuralOperation):
    """The cross product of two 3D vector fields."""

    a: Expression
    b: Expression

    @override
    def component(self, index: tuple[int, ...], mesh: Mesh) -> Expression:
        i = index[-1]
        j, k = (i + 1) % 3, (i + 2) % 3
        a_j, a_k = Component(self.a, (j,)), Component(self.a, (k,))
        b_j, b_k = Component(self.b, (j,)), Component(self.b, (k,))
        return a_j * b_k - a_k * b_j

    @override
    def compute(self, mesh: Mesh, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        a_x, a_y, a_z = a.unbind(dim=-4)
        b_x, b_y, b_z = b.unbind(dim=-4)
        return torch.stack(
            [a_y * b_z - a_z * b_y, a_z * b_x - a_x * b_z, a_x * b_y - a_y * b_x],
            dim=-4,
        )


@dataclass(frozen=True)
class CrossNormal2D(StructuralOperation):
    r"""The 2D vector $a \times (b \, e_z) = (a_y b, -a_x b)$ of a vector and a scalar.

    The scalar field is the component normal to the plane, as the 2D vorticity is.
    """

    a: Expression
    b: Expression

    @override
    def component(self, index: tuple[int, ...], mesh: Mesh) -> Expression:
        if index[-1] == 0:
            return Component(self.a, (1,)) * self.b
        return -(Component(self.a, (0,)) * self.b)

    @override
    def compute(self, mesh: Mesh, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return torch.stack([a[..., 1, :, :] * b, -a[..., 0, :, :] * b], dim=-3)


@dataclass(frozen=True)
class CrossProduct(Composite):
    r"""The cross product $a \times b$ of a vector field and a curl, in 2D or 3D.

    In 2D the curl $b$ is its scalar component normal to the plane.
    """

    a: Expression
    b: Expression

    @override
    def expand(self, mesh: Mesh) -> Expression:
        if mesh.dimension == 2:
            return CrossNormal2D(self.a, self.b)
        if mesh.dimension == 3:
            return Cross3D(self.a, self.b)
        raise ValueError(f"cross product needs a 2D or 3D mesh, got {mesh.dimension}D")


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
