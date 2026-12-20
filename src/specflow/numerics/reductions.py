r"""Global reductions: the volume average, the Parseval sum and the maximum."""

from dataclasses import dataclass
from typing import override

import torch

from specflow.graph.expressions import (
    ComponentwiseOperation,
    Expression,
    Operation,
)
from specflow.mesh import Mesh


@dataclass(frozen=True)
class VolumeAverage(ComponentwiseOperation):
    r"""The mean $\langle f \rangle$ of a field over the mesh points."""

    field_physical: Expression

    @override
    def compute(self, mesh: Mesh, field_physical: torch.Tensor) -> torch.Tensor:
        return mesh.decomposition.sum(field_physical).div_(mesh.points**mesh.dimension)

    @override
    def axes_after(self, mesh: Mesh, operands: tuple[int, ...]) -> int:
        return 0


@dataclass(frozen=True)
class ParsevalSum(ComponentwiseOperation):
    r"""The sum $\sum_n f(n)$ over every wavenumber of one value per wavenumber."""

    field_spectral: Expression

    @override
    def compute(self, mesh: Mesh, field_spectral: torch.Tensor) -> torch.Tensor:
        return mesh.decomposition.sum(field_spectral * mesh.parseval_weights)

    @override
    def axes_after(self, mesh: Mesh, operands: tuple[int, ...]) -> int:
        return 0


@dataclass(frozen=True)
class Maximum(Operation):
    r"""The maximum $\max f$ of a field over the mesh points."""

    field_physical: Expression

    @override
    def compute(self, mesh: Mesh, field_physical: torch.Tensor) -> torch.Tensor:
        return mesh.decomposition.max(field_physical)
