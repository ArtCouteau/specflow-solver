"""Operations applied to each element of a field."""

from dataclasses import dataclass
from typing import override

import torch

from specflow.graph.expressions import ComponentwiseOperation, Expression
from specflow.mesh import Mesh


@dataclass(frozen=True)
class Exp(ComponentwiseOperation):
    """The exponential $e^x$."""

    x: Expression

    @override
    def compute(self, mesh: Mesh, x: torch.Tensor) -> torch.Tensor:
        return torch.exp(x)


@dataclass(frozen=True)
class SafeReciprocal(ComponentwiseOperation):
    """The reciprocal $1 / x$, zero where $x$ is zero."""

    x: Expression

    @override
    def compute(self, mesh: Mesh, x: torch.Tensor) -> torch.Tensor:
        return x.reciprocal().masked_fill_(x == 0, 0.0)


@dataclass(frozen=True)
class Absolute(ComponentwiseOperation):
    """The magnitude $|x|$."""

    x: Expression

    @override
    def compute(self, mesh: Mesh, x: torch.Tensor) -> torch.Tensor:
        return x.abs()


@dataclass(frozen=True)
class SquaredNormScalar(ComponentwiseOperation):
    """The squared norm $|f|^2$ of a scalar field, real."""

    f: Expression

    @override
    def compute(self, mesh: Mesh, f: torch.Tensor) -> torch.Tensor:
        return f.abs().square_()


@dataclass(frozen=True)
class Conjugate(ComponentwiseOperation):
    """The complex conjugate $x^*$."""

    x: Expression

    @override
    def compute(self, mesh: Mesh, x: torch.Tensor) -> torch.Tensor:
        return x.conj_physical()


@dataclass(frozen=True)
class RealPart(ComponentwiseOperation):
    r"""The real part $\mathrm{Re}(x)$."""

    x: Expression

    @override
    def compute(self, mesh: Mesh, x: torch.Tensor) -> torch.Tensor:
        return x.real
