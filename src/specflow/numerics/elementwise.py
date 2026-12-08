"""Operations applied to each element of a field."""

import math
from dataclasses import dataclass
from typing import override

import torch

from specflow.graph.expressions import Expression, Operation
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
class SquaredNormScalar(Operation):
    """The squared norm $|f|^2$ of a scalar field, real."""

    f: Expression

    @override
    def compute(self, mesh: Mesh, f: torch.Tensor) -> torch.Tensor:
        return f.abs().square_()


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
