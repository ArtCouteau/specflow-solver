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
class Outer(Composite):
    """The tensor field $a_i b_j$ of a field $a$ and a vector field $b$, $j$ last."""

    a: Expression
    b: Expression

    @override
    def expand(self, mesh: Mesh) -> Expression:
        return Stack(
            tuple(
                Multiply(self.a, Component(self.b, (j,))) for j in range(mesh.dimension)
            )
        )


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
class Transpose(Composite):
    """The tensor field $t_{ji}$, its two component axes swapped."""

    t: Expression

    @override
    def expand(self, mesh: Mesh) -> Expression:
        d = mesh.dimension
        return Stack(
            tuple(
                Stack(tuple(Component(self.t, (i, j)) for j in range(d)))
                for i in range(d)
            )
        )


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
class Cross2D(Composite):
    """The scalar $a_x b_y - a_y b_x$ of two 2D vector fields."""

    a: Expression
    b: Expression

    @override
    def expand(self, mesh: Mesh) -> Expression:
        a_x, a_y = Component(self.a, (0,)), Component(self.a, (1,))
        b_x, b_y = Component(self.b, (0,)), Component(self.b, (1,))
        return a_x * b_y - a_y * b_x


@dataclass(frozen=True)
class Cross3D(Composite):
    """The cross product of two 3D vector fields."""

    a: Expression
    b: Expression

    @override
    def expand(self, mesh: Mesh) -> Expression:
        a = tuple(Component(self.a, (j,)) for j in range(3))
        b = tuple(Component(self.b, (k,)) for k in range(3))
        return Stack(
            tuple(a[j] * b[k] - a[k] * b[j] for j, k in ((1, 2), (2, 0), (0, 1)))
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
