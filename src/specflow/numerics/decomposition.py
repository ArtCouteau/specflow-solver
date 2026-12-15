"""The split of the mesh across ranks, through which FFTs and spatial reductions go."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import override

import torch


class Decomposition(ABC):
    """The interface every decomposition provides to the mesh and the physics."""

    points: int
    dimension: int

    @property
    @abstractmethod
    def rank(self) -> int:
        """The rank of this process."""

    @property
    @abstractmethod
    def spectral_slices(self) -> tuple[slice, ...]:
        """The local index ranges of the global spectral axes, one per spatial axis."""

    @property
    @abstractmethod
    def physical_slices(self) -> tuple[slice, ...]:
        """The local index ranges of the global physical axes, one per spatial axis."""

    @abstractmethod
    def to_spectral(self, field_physical: torch.Tensor) -> torch.Tensor:
        """Return the Fourier coefficients of a field, with forward normalization."""

    @abstractmethod
    def to_physical(self, field_spectral: torch.Tensor) -> torch.Tensor:
        """Return a field at the mesh points, with forward normalization."""

    @abstractmethod
    def sum(self, field: torch.Tensor) -> torch.Tensor:
        """Return the sum over the spatial axes, on the field's device."""

    @abstractmethod
    def max(self, field: torch.Tensor) -> torch.Tensor:
        """Return the maximum over the spatial axes, on the field's device."""

    @abstractmethod
    def binned_sum(
        self, field: torch.Tensor, bins: torch.Tensor, bin_count: int
    ) -> torch.Tensor:
        """Return the sum over the spatial axes of the values in each bin."""

    @abstractmethod
    def convolution_partner(
        self, field_spectral: torch.Tensor, wavenumber: tuple[int, ...]
    ) -> torch.Tensor:
        """Return $f(n - n')$ at each local $n'$, for the integer wavevector $n$."""

    @abstractmethod
    def gather(self, field_spectral: torch.Tensor) -> torch.Tensor:
        """Return the full field on rank 0, from the local part on each rank."""

    @abstractmethod
    def gather_plane(
        self, field_physical: torch.Tensor, *, axis: int, index: int
    ) -> torch.Tensor:
        """Return the full plane at ``index`` along a spatial axis, on rank 0."""

    @abstractmethod
    def scatter(self, field_spectral: torch.Tensor) -> torch.Tensor:
        """Return each rank's local part of a full field held on rank 0."""


@dataclass(frozen=True)
class SerialDecomposition(Decomposition):
    """The decomposition that gives the whole mesh to rank 0."""

    points: int
    dimension: int

    @property
    @override
    def rank(self) -> int:
        return 0

    @property
    @override
    def spectral_slices(self) -> tuple[slice, ...]:
        return (self.dimension - 1) * (slice(0, self.points),) + (
            slice(0, self.points // 2 + 1),
        )

    @property
    @override
    def physical_slices(self) -> tuple[slice, ...]:
        return self.dimension * (slice(0, self.points),)

    @override
    def to_spectral(self, field_physical: torch.Tensor) -> torch.Tensor:
        return torch.fft.rfftn(
            field_physical, s=self._sizes, dim=self._axes, norm="forward"
        )

    @override
    def to_physical(self, field_spectral: torch.Tensor) -> torch.Tensor:
        return torch.fft.irfftn(
            field_spectral, s=self._sizes, dim=self._axes, norm="forward"
        )

    @override
    def sum(self, field: torch.Tensor) -> torch.Tensor:
        return field.sum(dim=self._axes)

    @override
    def max(self, field: torch.Tensor) -> torch.Tensor:
        return field.amax(dim=self._axes)

    @override
    def binned_sum(
        self, field: torch.Tensor, bins: torch.Tensor, bin_count: int
    ) -> torch.Tensor:
        leading = field.shape[: -self.dimension]
        index = bins.to(field.device, torch.int64).expand_as(field)
        totals = field.new_zeros(*leading, bin_count)
        return totals.scatter_add_(
            -1, index.reshape(*leading, -1), field.reshape(*leading, -1)
        )

    @override
    def convolution_partner(
        self, field_spectral: torch.Tensor, wavenumber: tuple[int, ...]
    ) -> torch.Tensor:
        device = field_spectral.device
        line = torch.arange(self.points, device=device)
        line = (line + self.points // 2) % self.points - self.points // 2
        axes = (self.dimension - 1) * [line]
        axes.append(torch.arange(self.points // 2 + 1, device=device))
        grid = torch.meshgrid(*axes, indexing="ij")
        partners = [n - local for n, local in zip(wavenumber, grid, strict=True)]
        inside = torch.ones_like(partners[0], dtype=torch.bool)
        for partner in partners:
            inside &= partner.abs() < self.points // 2
        mirrored = partners[-1] < 0
        sign = 1 - 2 * mirrored.to(torch.int64)
        index = [(sign * partner) % self.points for partner in partners[:-1]]
        index.append((sign * partners[-1]).where(inside, 0))
        values = field_spectral[(..., *index)]
        values = torch.where(mirrored, values.conj_physical(), values)
        return values.where(inside, 0)

    @override
    def gather(self, field_spectral: torch.Tensor) -> torch.Tensor:
        return field_spectral

    @override
    def gather_plane(
        self, field_physical: torch.Tensor, *, axis: int, index: int
    ) -> torch.Tensor:
        return field_physical.select(self._axes[axis], index).clone()

    @override
    def scatter(self, field_spectral: torch.Tensor) -> torch.Tensor:
        return field_spectral

    @property
    def _axes(self) -> tuple[int, ...]:
        return tuple(range(-self.dimension, 0))

    @property
    def _sizes(self) -> tuple[int, ...]:
        return self.dimension * (self.points,)
