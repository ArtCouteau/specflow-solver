"""The arrays of the plan's mesh: geometry atoms and the composites built on them."""

import math
from dataclasses import dataclass
from typing import override

import torch

from specflow.graph.expressions import (
    Composite,
    Constant,
    Expression,
    Geometry,
    Multiply,
)
from specflow.mesh import Mesh
from specflow.numerics.components import SquaredNormVector


@dataclass(frozen=True)
class IntegerWavenumbers(Geometry):
    """The integer wavenumbers $n$ of the local modes, as int64, on a first axis."""

    @override
    def read(self, mesh: Mesh) -> torch.Tensor:
        return mesh.integer_wavenumbers


@dataclass(frozen=True)
class DerivativeWavenumbers(Geometry):
    r"""The wavenumbers $\kappa$ of the local modes, zero on the Nyquist modes."""

    @override
    def read(self, mesh: Mesh) -> torch.Tensor:
        return mesh.derivative_wavenumbers


@dataclass(frozen=True)
class InverseWavenumbersSquared(Geometry):
    r"""The inverse $1 / \kappa^2$ of the derivative wavenumbers, 0 at $\kappa = 0$."""

    @override
    def read(self, mesh: Mesh) -> torch.Tensor:
        return mesh.inverse_wavenumbers_squared


@dataclass(frozen=True)
class ParsevalWeights(Geometry):
    r"""The weight of each local mode in a sum over the full spectrum, 1 or 2."""

    @override
    def read(self, mesh: Mesh) -> torch.Tensor:
        return mesh.parseval_weights


@dataclass(frozen=True)
class Coordinates(Geometry):
    """The coordinates $x$ of the local mesh points, on a first axis."""

    @override
    def read(self, mesh: Mesh) -> torch.Tensor:
        return mesh.coordinates


@dataclass(frozen=True)
class Wavenumbers(Composite):
    r"""The wavenumbers $\kappa = 2 \pi n / L$ of the local modes, on a first axis."""

    @override
    def expand(self, mesh: Mesh) -> Expression:
        return Multiply(IntegerWavenumbers(), Constant(2 * math.pi / mesh.length))


@dataclass(frozen=True)
class WavenumbersSquared(Composite):
    r"""The squared wavenumbers $\kappa^2$ of the local modes."""

    @override
    def expand(self, mesh: Mesh) -> Expression:
        return SquaredNormVector(Wavenumbers())
