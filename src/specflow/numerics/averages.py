r"""Spatial averages $\langle \cdot \rangle$, at the mesh points or as Parseval sums."""

from dataclasses import dataclass
from typing import override

import torch

from specflow.graph.expressions import Composite, Expression, Operation
from specflow.mesh import Mesh
from specflow.numerics.operations import SquaredNormScalar, SquaredNormVector


@dataclass(frozen=True)
class VolumeAverage(Operation):
    r"""The mean $\langle f \rangle$ of a field over the mesh points."""

    field_physical: Expression

    @override
    def compute(self, mesh: Mesh, field_physical: torch.Tensor) -> torch.Tensor:
        return mesh.decomposition.sum(field_physical).div_(mesh.points**mesh.dimension)


@dataclass(frozen=True)
class ParsevalSum(Operation):
    r"""The sum $\sum_n f(n)$ over every wavenumber of one value per wavenumber."""

    field_spectral: Expression

    @override
    def compute(self, mesh: Mesh, field_spectral: torch.Tensor) -> torch.Tensor:
        return mesh.decomposition.sum(field_spectral * mesh.parseval_weights)


@dataclass(frozen=True)
class Maximum(Operation):
    r"""The maximum $\max f$ of a field over the mesh points."""

    field_physical: Expression

    @override
    def compute(self, mesh: Mesh, field_physical: torch.Tensor) -> torch.Tensor:
        return mesh.decomposition.max(field_physical)


@dataclass(frozen=True)
class RmsScalar(Composite):
    r"""The root mean square $\langle f^2 \rangle^{1/2}$ of a spectral scalar."""

    field_spectral: Expression

    @override
    def expand(self, mesh: Mesh) -> Expression:
        return ParsevalSum(SquaredNormScalar(self.field_spectral)) ** 0.5


@dataclass(frozen=True)
class RmsVector(Composite):
    r"""The root mean square $\langle f_i f_i \rangle^{1/2}$ of a spectral vector."""

    field_spectral: Expression

    @override
    def expand(self, mesh: Mesh) -> Expression:
        return ParsevalSum(SquaredNormVector(self.field_spectral)) ** 0.5


@dataclass(frozen=True)
class RelativeErrorScalar(Composite):
    r"""The relative L2 error $\|f - r\| / \|r\|$ of a spectral scalar field."""

    field_spectral: Expression
    reference_spectral: Expression

    @override
    def expand(self, mesh: Mesh) -> Expression:
        difference_spectral = self.field_spectral - self.reference_spectral
        squares = ParsevalSum(SquaredNormScalar(difference_spectral))
        reference = ParsevalSum(SquaredNormScalar(self.reference_spectral))
        return (squares / reference) ** 0.5


@dataclass(frozen=True)
class RelativeErrorVector(Composite):
    r"""The relative L2 error $\|f - r\| / \|r\|$ of a spectral vector field."""

    field_spectral: Expression
    reference_spectral: Expression

    @override
    def expand(self, mesh: Mesh) -> Expression:
        difference_spectral = self.field_spectral - self.reference_spectral
        squares = ParsevalSum(SquaredNormVector(difference_spectral))
        reference = ParsevalSum(SquaredNormVector(self.reference_spectral))
        return (squares / reference) ** 0.5
