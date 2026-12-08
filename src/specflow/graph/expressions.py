"""Expressions, the nodes of a computation graph."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, override

import torch

if TYPE_CHECKING:
    from specflow.mesh import Mesh


@dataclass(frozen=True)
class Expression:
    """A node of a computation graph: a leaf, an input, an operation or a composite."""

    def __add__(self, other: Expression | float) -> Expression:
        if isinstance(other, Expression):
            return Add(self, other)
        return Shift(self, offset=other)

    def __radd__(self, other: float) -> Expression:
        return Shift(self, offset=other)

    def __sub__(self, other: Expression | float) -> Expression:
        if isinstance(other, Expression):
            return Subtract(self, other)
        return Shift(self, offset=-other)

    def __rsub__(self, other: float) -> Expression:
        return Shift(Negate(self), offset=other)

    def __mul__(self, other: Expression | float) -> Expression:
        if isinstance(other, Expression):
            return Multiply(self, other)
        return Scale(self, factor=other)

    def __rmul__(self, other: float) -> Expression:
        return Scale(self, factor=other)

    def __truediv__(self, other: Expression | float) -> Expression:
        if isinstance(other, Expression):
            return Divide(self, other)
        return Scale(self, factor=1 / other)

    def __rtruediv__(self, other: float) -> Expression:
        return Scale(Power(self, exponent=-1.0), factor=other)

    def __pow__(self, exponent: float) -> Expression:
        return Power(self, exponent=exponent)

    def __neg__(self) -> Expression:
        return Negate(self)


@dataclass(frozen=True, eq=False)
class Leaf(Expression):
    """Data from outside the graph: a tensor its owner may update in place.

    A leaf equals only itself. A plan merges two leaves of the same tensor and
    reads the tensor each time it is evaluated.
    """

    name: str
    tensor: torch.Tensor = field(repr=False)

    @override
    def __eq__(self, other: object) -> bool:
        return self is other

    @override
    def __hash__(self) -> int:
        return object.__hash__(self)


@dataclass(frozen=True)
class Input(Expression):
    """A leaf bound by name to a tensor when a plan is evaluated."""

    name: str


@dataclass(frozen=True)
class Operation(Expression, ABC):
    """An expression that computes a tensor from its operands' tensors."""

    @abstractmethod
    def compute(self, mesh: Mesh, *args: Any, **kwargs: Any) -> torch.Tensor:
        """Return the tensor of the operation."""


@dataclass(frozen=True)
class Composite(Expression, ABC):
    """A named expression that a plan expands into other expressions."""

    @abstractmethod
    def expand(self, mesh: Mesh) -> Expression:
        """Return the expression this composite stands for, built from its fields."""


@dataclass(frozen=True)
class Add(Operation):
    """The sum $a + b$."""

    a: Expression
    b: Expression

    @override
    def compute(self, mesh: Mesh, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return a + b


@dataclass(frozen=True)
class Subtract(Operation):
    """The difference $a - b$."""

    a: Expression
    b: Expression

    @override
    def compute(self, mesh: Mesh, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return a - b


@dataclass(frozen=True)
class Multiply(Operation):
    """The product $a b$."""

    a: Expression
    b: Expression

    @override
    def compute(self, mesh: Mesh, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return a * b


@dataclass(frozen=True)
class Divide(Operation):
    """The quotient $a / b$."""

    a: Expression
    b: Expression

    @override
    def compute(self, mesh: Mesh, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return a / b


@dataclass(frozen=True)
class Negate(Operation):
    """The opposite $-x$."""

    x: Expression

    @override
    def compute(self, mesh: Mesh, x: torch.Tensor) -> torch.Tensor:
        return torch.neg(x)


@dataclass(frozen=True)
class Scale(Operation):
    """The product $x c$ by a number $c$, ``factor``."""

    x: Expression
    factor: float

    @override
    def compute(self, mesh: Mesh, x: torch.Tensor) -> torch.Tensor:
        return x * self.factor


@dataclass(frozen=True)
class Shift(Operation):
    """The sum $x + c$ with a number $c$, ``offset``."""

    x: Expression
    offset: float

    @override
    def compute(self, mesh: Mesh, x: torch.Tensor) -> torch.Tensor:
        return x + self.offset


@dataclass(frozen=True)
class Power(Operation):
    """The power $x^p$ to a number $p$, ``exponent``."""

    x: Expression
    exponent: float

    @override
    def compute(self, mesh: Mesh, x: torch.Tensor) -> torch.Tensor:
        return torch.pow(x, self.exponent)


@dataclass(frozen=True)
class Constant(Operation):
    """A number, as a 0-D tensor in the mesh's dtype and on its device."""

    value: float

    @override
    def compute(self, mesh: Mesh) -> torch.Tensor:
        return torch.tensor(self.value, dtype=mesh.dtype, device=mesh.device)


def total(expressions: Sequence[Expression]) -> Expression:
    """Return the sum of the expressions, left to right, zero for none."""
    if not expressions:
        return Constant(0.0)
    result = expressions[0]
    for expression in expressions[1:]:
        result = result + expression
    return result
