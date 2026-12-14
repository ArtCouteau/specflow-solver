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
    """A node of a computation graph: a leaf, an operation or a composite."""

    def __add__(self, other: Expression | float) -> Expression:
        if isinstance(other, Expression):
            return Total((self, other))
        return Shift(self, offset=other)

    def __radd__(self, other: float) -> Expression:
        return Shift(self, offset=other)

    def __sub__(self, other: Expression | float) -> Expression:
        if isinstance(other, Expression):
            return Total((self, Scale(other, factor=-1.0)))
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


@dataclass(frozen=True)
class Leaf(Expression, ABC):
    """An expression with no operands: an argument, capture, geometry or constant."""


@dataclass(frozen=True)
class Argument(Leaf):
    """A value handed to a plan at each evaluation, by name.

    Two arguments of one name are equal, so a plan merges them.
    """

    name: str


@dataclass(frozen=True, eq=False)
class Capture(Leaf):
    """The live tensor of the object that owns it, which updates it in place.

    A capture equals only itself, so a plan merges two only when they are one
    object, and reads the tensor each time it is evaluated.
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
class Geometry(Leaf, ABC):
    """An array of the plan's mesh, read once when the plan is built."""

    @abstractmethod
    def read(self, mesh: Mesh) -> torch.Tensor:
        """Return the array, on the mesh's device unless the node says otherwise."""


@dataclass(frozen=True)
class Constant(Leaf):
    """A number, as a 0-D tensor in the mesh's dtype and on its device."""

    value: float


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
class ComponentwiseOperation(Operation):
    """An operation whose components read that component of each operand that splits."""


@dataclass(frozen=True)
class ComponentwiseReduction(ComponentwiseOperation, ABC):
    """A componentwise operation that replaces the spatial axes after the components."""

    @abstractmethod
    def axes_after(self, mesh: Mesh) -> int:
        """Return how many axes the result has after its component axes."""


@dataclass(frozen=True)
class StructuralOperation(Operation, ABC):
    """An operation whose components are expressions of its operands' components."""

    @abstractmethod
    def component(self, index: tuple[int, ...], mesh: Mesh) -> Expression:
        """Return the component at a nonempty ``index``."""

    def axes(self, operands: tuple[int, ...]) -> int:
        """Return a lower bound on the result's component axes from its operands'."""
        return max(1, *operands)


@dataclass(frozen=True)
class Multiply(ComponentwiseOperation):
    """The product $a b$."""

    a: Expression
    b: Expression

    @override
    def compute(self, mesh: Mesh, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return a * b


@dataclass(frozen=True)
class Divide(ComponentwiseOperation):
    """The quotient $a / b$."""

    a: Expression
    b: Expression

    @override
    def compute(self, mesh: Mesh, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return a / b


@dataclass(frozen=True)
class Negate(ComponentwiseOperation):
    """The opposite $-x$."""

    x: Expression

    @override
    def compute(self, mesh: Mesh, x: torch.Tensor) -> torch.Tensor:
        return torch.neg(x)


@dataclass(frozen=True)
class Scale(ComponentwiseOperation):
    """The product $x c$ by a number $c$, ``factor``."""

    x: Expression
    factor: complex

    @override
    def compute(self, mesh: Mesh, x: torch.Tensor) -> torch.Tensor:
        return x * self.factor


@dataclass(frozen=True)
class Shift(ComponentwiseOperation):
    """The sum $x + c$ with a number $c$, ``offset``."""

    x: Expression
    offset: float

    @override
    def compute(self, mesh: Mesh, x: torch.Tensor) -> torch.Tensor:
        return x + self.offset


@dataclass(frozen=True)
class Power(ComponentwiseOperation):
    """The power $x^p$ to a number $p$, ``exponent``."""

    x: Expression
    exponent: float

    @override
    def compute(self, mesh: Mesh, x: torch.Tensor) -> torch.Tensor:
        return torch.pow(x, self.exponent)


@dataclass(frozen=True)
class Total(ComponentwiseOperation):
    r"""The sum $\sum_k t_k$ of ``terms``, which a plan accumulates in place.

    A plan adds each term as soon as it exists, a repeated term once with its count,
    and fuses a product or a scaled term into the addition.
    """

    terms: tuple[Expression, ...]

    @override
    def compute(self, mesh: Mesh, terms: tuple[torch.Tensor, ...]) -> torch.Tensor:
        """Return the sum out of place, which a plan never calls."""
        result = terms[0]
        for term in terms[1:]:
            result = result + term
        return result

    @staticmethod
    def slot(
        accumulator: torch.Tensor, slot: tuple[int, ...], axes_after: int
    ) -> torch.Tensor:
        """Return the view of a running sum that the terms at ``slot`` add into."""
        for position in reversed(slot):
            accumulator = accumulator.select(-axes_after - 1, position)
        return accumulator

    def open(
        self,
        term: torch.Tensor,
        count: int,
        slot: tuple[int, ...],
        axes_after: int,
        mesh: Mesh,
        *,
        owned: bool,
    ) -> torch.Tensor:
        """Return a new running sum of the term, written in the term when ``owned``."""
        if slot:
            shape = list(term.shape)
            for _ in slot:
                shape.insert(len(shape) - axes_after, mesh.dimension)
            accumulator = term.new_zeros(shape)
            Total.slot(accumulator, slot, axes_after).add_(term, alpha=count)
            return accumulator
        if not owned:
            return term * count
        return term.mul_(count) if count != 1 else term

    def add(
        self,
        accumulator: torch.Tensor,
        term: torch.Tensor,
        alpha: complex,
        slot: tuple[int, ...],
        axes_after: int,
    ) -> None:
        """Add ``alpha`` times the term into the running sum, in place."""
        Total.slot(accumulator, slot, axes_after).add_(term, alpha=alpha)

    def add_product(
        self,
        accumulator: torch.Tensor,
        factors: tuple[torch.Tensor, torch.Tensor],
        count: int,
        slot: tuple[int, ...],
        axes_after: int,
    ) -> None:
        """Add the product of the factors into the running sum, fused and in place."""
        a, b = factors
        Total.slot(accumulator, slot, axes_after).addcmul_(a, b, value=count)

    def widened(
        self,
        accumulator: torch.Tensor,
        term: torch.Tensor,
        alpha: complex,
        slot: tuple[int, ...],
        axes_after: int,
    ) -> torch.Tensor:
        """Return the running sum plus ``alpha`` times the term, out of place."""
        addend = term if alpha == 1 else term * alpha
        if not slot:
            return accumulator + addend
        dtype = torch.result_type(accumulator, addend)
        result = accumulator.to(dtype=dtype, copy=True)
        Total.slot(result, slot, axes_after).add_(addend)
        return result


@dataclass(frozen=True)
class Component(Operation):
    r"""The component of ``field`` at ``index``, a view of it.

    The index counts from the last component axis: ``(j,)`` gives $f_j$ on a vector
    and the column $f_{\cdot j}$ on a tensor, ``(i, j)`` the last two axes. Leading
    axes stay free, and an empty index is the field itself.
    """

    field: Expression
    index: tuple[int, ...]
    axes_after: int | None = None

    @override
    def compute(self, mesh: Mesh, field: torch.Tensor) -> torch.Tensor:
        axis = _component_axis(self.axes_after, mesh)
        result = field
        for position in reversed(self.index):
            result = result.select(axis, position)
        return result


@dataclass(frozen=True)
class Stack(Operation):
    """The field of scalar ``components``, along a new last component axis.

    A plan resolves a `Component` of a `Stack` to the stacked operand.
    """

    components: tuple[Expression, ...]
    axes_after: int | None = None

    @override
    def compute(self, mesh: Mesh, components: tuple[torch.Tensor, ...]) -> torch.Tensor:
        return torch.stack(components, dim=_component_axis(self.axes_after, mesh))


@dataclass(frozen=True)
class Derivative(ComponentwiseOperation):
    r"""The derivative $i \kappa_j f$ of a spectral field along ``axis`` $j$."""

    field_spectral: Expression
    axis: int

    @override
    def compute(self, mesh: Mesh, field_spectral: torch.Tensor) -> torch.Tensor:
        return (field_spectral * mesh.wavenumbers[self.axis]).mul_(1j)


def _component_axis(axes_after: int | None, mesh: Mesh) -> int:
    return -(mesh.dimension if axes_after is None else axes_after) - 1


def total(expressions: Sequence[Expression]) -> Expression:
    """Return the `Total` of the expressions, the expression for one, zero for none."""
    if not expressions:
        return Constant(0.0)
    if len(expressions) == 1:
        return expressions[0]
    return Total(tuple(expressions))
