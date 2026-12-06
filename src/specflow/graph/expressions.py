r"""Expressions, the nodes of a computation graph.

An expression is an ``Input``, a leaf bound by name to a tensor when a plan is
evaluated, an ``Operation``, which computes one tensor from its operands' tensors, or a
``Composite``, which a plan expands into other expressions. Every node is a frozen
dataclass: a field holding an expression is an operand, any other field a parameter,
a plain value or an object compared by identity, and never a tensor. Nodes compare by
their fields, so equal nodes built anywhere are one node in a plan. Between two
expressions, ``+``, ``-``, ``*``, ``/`` and unary ``-`` build ``Add``, ``Subtract``,
``Multiply``, ``Divide`` and ``Negate``; with a number, ``*`` and ``/`` build ``Scale``,
``+`` and ``-`` build ``Shift`` and ``**`` builds ``Power``, and ``c / x`` is
$c \, x^{-1}$. ``Constant`` is a number, such as an empty sum. Nothing about tensors
is checked.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, override

import torch

from specflow.mesh import Mesh


@dataclass(frozen=True)
class Expression:
    """A node of a computation graph: an input, an operation or a composite."""

    def __add__(self, other: "Expression | float") -> "Expression":
        if isinstance(other, Expression):
            return Add(self, other)
        return Shift(self, offset=other)

    def __radd__(self, other: float) -> "Expression":
        return Shift(self, offset=other)

    def __sub__(self, other: "Expression | float") -> "Expression":
        if isinstance(other, Expression):
            return Subtract(self, other)
        return Shift(self, offset=-other)

    def __rsub__(self, other: float) -> "Expression":
        return Shift(Negate(self), offset=other)

    def __mul__(self, other: "Expression | float") -> "Expression":
        if isinstance(other, Expression):
            return Multiply(self, other)
        return Scale(self, factor=other)

    def __rmul__(self, other: float) -> "Expression":
        return Scale(self, factor=other)

    def __truediv__(self, other: "Expression | float") -> "Expression":
        if isinstance(other, Expression):
            return Divide(self, other)
        return Scale(self, factor=1 / other)

    def __rtruediv__(self, other: float) -> "Expression":
        return Scale(Power(self, exponent=-1.0), factor=other)

    def __pow__(self, exponent: float) -> "Expression":
        return Power(self, exponent=exponent)

    def __neg__(self) -> "Expression":
        return Negate(self)


@dataclass(frozen=True)
class Input(Expression):
    """A leaf bound by name to a tensor when a plan is evaluated."""

    name: str


@dataclass(frozen=True)
class Operation(Expression, ABC):
    """An expression that computes a tensor from its operands' tensors."""

    @abstractmethod
    def compute(self, mesh: Mesh, *args: Any, **kwargs: Any) -> torch.Tensor:
        """Return the tensor of the operation.

        An operation overrides this with one named parameter per operand, in field
        order, reads its parameters from itself, never modifies an operand and never
        calls another node.
        """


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
