"""Moments and histograms of fields in physical space, and what is formed from them."""

from dataclasses import dataclass
from typing import override

import torch

from specflow.graph.expressions import (
    ComponentwiseReduction,
    Expression,
    Operation,
)
from specflow.graph.with_attributes import WithAttributes
from specflow.mesh import Mesh


@dataclass(frozen=True)
class RawMoments(ComponentwiseReduction):
    r"""The raw moments $\langle f^p \rangle$ for $p = 1, \dots, P$."""

    field_physical: Expression
    order: int = 4

    @override
    def compute(self, mesh: Mesh, field_physical: torch.Tensor) -> torch.Tensor:
        moments = field_physical.new_empty(
            self.order, *field_physical.shape[: -mesh.dimension]
        )
        power_physical = field_physical.clone()
        for index in range(self.order):
            if index:
                power_physical.mul_(field_physical)
            moments[index] = mesh.decomposition.sum(power_physical)
        return moments.div_(mesh.points**mesh.dimension)

    @override
    def axes_after(self, mesh: Mesh) -> int:
        return 0


@dataclass(frozen=True)
class HistogramEdges(Operation):
    """The edges of ``bins`` equal bins from ``-bound`` to ``bound``."""

    bound: float
    bins: int

    @override
    def compute(self, mesh: Mesh) -> torch.Tensor:
        return _edges(mesh, self.bound, self.bins)


@dataclass(frozen=True)
class Histogram(ComponentwiseReduction):
    """The integer counts of a field over the bins of ``HistogramEdges``."""

    field_physical: Expression
    bound: float
    bins: int

    @override
    def compute(self, mesh: Mesh, field_physical: torch.Tensor) -> torch.Tensor:
        edges = _edges(mesh, self.bound, self.bins)
        indices_physical = torch.bucketize(field_physical, edges, right=True)
        ones_physical = indices_physical.new_ones(()).expand_as(indices_physical)
        return mesh.decomposition.binned_sum(
            ones_physical, indices_physical, self.bins + 2
        )

    @override
    def axes_after(self, mesh: Mesh) -> int:
        return 1


def histogram(field_physical: Expression, bound: float, bins: int) -> WithAttributes:
    """Return the counts of ``Histogram``, with their ``edges`` as attributes."""
    return WithAttributes(
        Histogram(field_physical, bound, bins),
        {"edges": HistogramEdges(bound, bins)},
    )


@dataclass(frozen=True)
class StandardizedMoments(Operation):
    """The standardized moments of raw moments, zero where the variance is round-off."""

    moments: Expression

    @override
    def compute(self, mesh: Mesh, moments: torch.Tensor) -> torch.Tensor:
        if moments.shape[0] < 4:
            raise ValueError(
                f"standardized moments need the raw moments of orders 1 to 4, "
                f"got {moments.shape[0]}"
            )
        first, second, third, fourth = moments[:4]
        mean_square = first.square()
        variance = (second - mean_square).clamp_(min=0)
        third_central = third - 3 * first * second + 2 * first * mean_square
        fourth_central = (
            fourth
            - 4 * first * third
            + 6 * mean_square * second
            - 3 * mean_square.square()
        )
        constant = variance <= torch.finfo(variance.dtype).eps * second
        skewness = third_central.div_(variance.pow(1.5))
        flatness = fourth_central.div_(variance.square())
        skewness.masked_fill_(constant, 0)
        flatness.masked_fill_(constant, 0)
        return torch.stack([first, variance, skewness, flatness])


@dataclass(frozen=True)
class ProbabilityDensity(Operation):
    """The probability density in each bin from counts over edges."""

    counts: Expression
    edges: Expression

    @override
    def compute(
        self, mesh: Mesh, counts: torch.Tensor, edges: torch.Tensor
    ) -> torch.Tensor:
        total = counts.sum(-1, keepdim=True).to(edges.dtype)
        density = counts[..., 1:-1].to(edges.dtype, copy=True)
        return density.div_(total).div_(edges.diff())


def _edges(mesh: Mesh, bound: float, bins: int) -> torch.Tensor:
    return torch.linspace(-bound, bound, bins + 1, dtype=mesh.dtype, device=mesh.device)
