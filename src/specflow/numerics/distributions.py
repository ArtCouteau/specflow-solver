"""Moments and histograms of fields in physical space, and what is formed from them."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import override

import torch

from specflow.graph.expressions import (
    ComponentwiseOperation,
    Expression,
    Operation,
)
from specflow.graph.requests import Coordinate, Request
from specflow.mesh import Mesh


@dataclass(frozen=True)
class RawMoments(ComponentwiseOperation):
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
    def axes_after(self, mesh: Mesh, operands: tuple[int, ...]) -> int:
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
class HistogramCentres(Operation):
    """The centres of the bins of ``Histogram``, its two outer bins one width beyond."""

    bound: float
    bins: int

    @override
    def compute(self, mesh: Mesh) -> torch.Tensor:
        edges = _edges(mesh, self.bound, self.bins)
        width = edges[1] - edges[0]
        return torch.cat([edges[:1] - width, edges]) + width / 2


@dataclass(frozen=True)
class Histogram(ComponentwiseOperation):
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
    def axes_after(self, mesh: Mesh, operands: tuple[int, ...]) -> int:
        return 1


def histogram(
    field_physical: Expression,
    bound: float,
    bins: int,
    name: str,
    label: str,
    components: Sequence[Coordinate] = (),
) -> Request:
    """Return the counts of ``Histogram`` over the bin centres named ``name``."""
    return Request(
        Histogram(field_physical, bound, bins),
        r"$N$",
        (*components, Coordinate(name, label, HistogramCentres(bound, bins))),
        {"edges": HistogramEdges(bound, bins)},
    )


@dataclass(frozen=True)
class MomentOrders(Operation):
    """The orders 1 to ``order`` of moments."""

    order: int

    @override
    def compute(self, mesh: Mesh) -> torch.Tensor:
        return torch.arange(1, self.order + 1, dtype=mesh.dtype, device=mesh.device)


def raw_moments(
    field_physical: Expression,
    label: str,
    components: Sequence[Coordinate] = (),
    order: int = 4,
) -> Request:
    """Return the ``RawMoments`` of a field over its orders and components."""
    return Request(
        RawMoments(field_physical, order),
        label,
        (Coordinate("order", "$p$", MomentOrders(order)), *components),
    )


def standardized_moments(
    moments: Expression, label: str, components: Sequence[Coordinate] = ()
) -> Request:
    """Return the ``StandardizedMoments`` over their orders and components."""
    return Request(
        StandardizedMoments(moments),
        label,
        (Coordinate("order", "$p$", MomentOrders(4)), *components),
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
