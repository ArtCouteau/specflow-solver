"""Moments and histograms of fields in physical space, and what is formed from them.

Moments and counts are sums over the spatial axes, through the decomposition, and keep
every other axis of the field. They are what a statistic averages; standardized
moments and densities are formed afterwards, from the averages.
"""

from dataclasses import dataclass
from typing import override

import torch

from specflow.graph.expressions import Expression, Operation
from specflow.mesh import Mesh


@dataclass(frozen=True)
class RawMoments(Operation):
    r"""The raw moments $\langle f^p \rangle$ for $p = 1, \dots, P$.

    $P$ is ``order``. The order axis leads, $p = 1$ first, followed by the
    non-spatial axes of the field.
    """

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


@dataclass(frozen=True)
class HistogramEdges(Operation):
    """The edges of ``bins`` equal bins from ``-bound`` to ``bound``.

    They are those of the counts of ``Histogram``, for their densities.
    """

    bound: float
    bins: int

    @override
    def compute(self, mesh: Mesh) -> torch.Tensor:
        return _edges(mesh, self.bound, self.bins)


@dataclass(frozen=True)
class Histogram(Operation):
    """The integer counts of a field over the bins of ``HistogramEdges``.

    The bins $[e_i, e_{i+1})$ are half-open and form a last axis, after an underflow
    count of the values below ``-bound`` and before an overflow count of the values at
    or above ``bound``.
    """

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


@dataclass(frozen=True)
class StandardizedMoments(Operation):
    r"""The mean, variance, skewness and flatness from raw moments, on a leading axis.

    The skewness is $\langle f'^3 \rangle / \langle f'^2 \rangle^{3/2}$ and the
    flatness $\langle f'^4 \rangle / \langle f'^2 \rangle^2$. Only the first four
    orders are read, and fewer raise a ``ValueError``. A variance below zero by
    round-off is zero, and the skewness and flatness of a component of zero variance
    are NaN.
    """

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
        constant = variance == 0
        skewness = third_central.div_(variance.pow(1.5))
        flatness = fourth_central.div_(variance.square())
        skewness.masked_fill_(constant, torch.nan)
        flatness.masked_fill_(constant, torch.nan)
        return torch.stack([first, variance, skewness, flatness])


@dataclass(frozen=True)
class ProbabilityDensity(Operation):
    """The probability density in each bin from counts over edges.

    The counts carry the underflow and overflow of ``Histogram``, which enter the
    total but have no density, so that the density integrates to the fraction of
    values within the edges.
    """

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
