"""The operators of the catalogue: functions of a field."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import override

import torch

from specflow.catalogue.base import (
    Context,
    Diagnostic,
    Field,
    Physical,
    Profile,
    Scalar,
    Spectral,
)
from specflow.mesh import Mesh
from specflow.processing import spectra
from specflow.processing.distributions import histogram, raw_moments


@dataclass(frozen=True)
class ToPhysical(Field[Physical]):
    """A spectral field transformed to physical space."""

    field: Field[Spectral]

    @property
    @override
    def space(self) -> type[Physical]:
        return Physical

    @property
    @override
    def inputs(self) -> tuple[Diagnostic, ...]:
        return (self.field,)

    @override
    def compute(self, inputs: Sequence[torch.Tensor], context: Context) -> torch.Tensor:
        return context.mesh.decomposition.to_physical(inputs[0])


@dataclass(frozen=True)
class ToSpectral(Field[Spectral]):
    """A physical field transformed to spectral space."""

    field: Field[Physical]

    @property
    @override
    def space(self) -> type[Spectral]:
        return Spectral

    @property
    @override
    def inputs(self) -> tuple[Diagnostic, ...]:
        return (self.field,)

    @override
    def compute(self, inputs: Sequence[torch.Tensor], context: Context) -> torch.Tensor:
        return context.mesh.decomposition.to_spectral(inputs[0])


@dataclass(frozen=True)
class Average(Scalar):
    r"""The average $\langle f \rangle$ of a field, keeping its component axes.

    The average of a spectral field is its sum over the wavenumbers, so that the
    average of a quantity per mode is the average of the field it splits.
    """

    field: Field[Physical] | Field[Spectral]

    @property
    @override
    def inputs(self) -> tuple[Diagnostic, ...]:
        return (self.field,)

    @override
    def compute(self, inputs: Sequence[torch.Tensor], context: Context) -> torch.Tensor:
        mesh = context.mesh
        if self.field.space is Spectral:
            return mesh.decomposition.sum(inputs[0] * mesh.parseval_weights)
        return mesh.decomposition.sum(inputs[0]).div_(mesh.points**mesh.dimension)


@dataclass(frozen=True)
class Moments(Scalar):
    r"""The raw moments $\langle f^p \rangle$ of a field, for $p = 1, \dots, P$.

    $P$ is ``order``. The order axis leads, $p = 1$ first, followed by the component
    axes of the field.

    Raises:
        ValueError: The order is below one.
    """

    field: Field[Physical]
    order: int = 4

    def __post_init__(self) -> None:
        if self.order < 1:
            raise ValueError(f"moments need an order of at least 1, got {self.order}")

    @property
    @override
    def inputs(self) -> tuple[Diagnostic, ...]:
        return (self.field,)

    @override
    def compute(self, inputs: Sequence[torch.Tensor], context: Context) -> torch.Tensor:
        return raw_moments(context.mesh, inputs[0], self.order)


@dataclass(frozen=True)
class Histogram(Scalar):
    """The integer counts of a field over uniform bins between two bounds.

    The bins form a last axis, after an underflow count and before an overflow
    count; their edges are an attribute.

    Raises:
        ValueError: The bounds are out of order, or there is no bin.
    """

    field: Field[Physical]
    lower: float
    upper: float
    bins: int

    def __post_init__(self) -> None:
        if not self.lower < self.upper:
            raise ValueError(
                f"histogram bounds out of order: lower {self.lower}, upper {self.upper}"
            )
        if self.bins < 1:
            raise ValueError(f"a histogram needs at least 1 bin, got {self.bins}")

    @property
    @override
    def inputs(self) -> tuple[Diagnostic, ...]:
        return (self.field,)

    @override
    def compute(self, inputs: Sequence[torch.Tensor], context: Context) -> torch.Tensor:
        mesh = context.mesh
        return histogram(mesh, inputs[0], self._edges(mesh).to(mesh.device))

    @override
    def attributes(self, mesh: Mesh) -> Mapping[str, float | tuple[float, ...]]:
        return {"edges": tuple(self._edges(mesh).to(torch.float64).tolist())}

    def _edges(self, mesh: Mesh) -> torch.Tensor:
        return torch.linspace(self.lower, self.upper, self.bins + 1, dtype=mesh.dtype)


@dataclass(frozen=True)
class Slice(Diagnostic):
    """A field at one index of one spatial axis, on the serial decomposition only.

    Its axis and index are attributes. Being one spatial axis short, it is neither
    a field nor a scalar, and no operator takes it. The decomposition can gather
    only a spectral field, so a slice refuses a decomposition over several ranks.
    """

    field: Field[Physical]
    axis: int
    index: int

    @property
    @override
    def inputs(self) -> tuple[Diagnostic, ...]:
        return (self.field,)

    @override
    def compute(self, inputs: Sequence[torch.Tensor], context: Context) -> torch.Tensor:
        mesh = context.mesh
        return inputs[0].select(self.axis - mesh.dimension, self.index).clone()

    @override
    def attributes(self, mesh: Mesh) -> Mapping[str, float | tuple[float, ...]]:
        return {"axis": self.axis, "index": self.index}

    @override
    def misfits(self, mesh: Mesh) -> tuple[str, ...]:
        found: list[str] = []
        ranks = mesh.decomposition.world_size
        if ranks > 1:
            found.append(
                f"a slice needs the serial decomposition, not one over {ranks} ranks"
            )
        if not 0 <= self.axis < mesh.dimension:
            found.append(f"slice axis {self.axis} is outside a {mesh.dimension}D mesh")
        if not 0 <= self.index < mesh.points:
            found.append(
                f"slice index {self.index} is outside a mesh of {mesh.points} points"
            )
        return tuple(found)


@dataclass(frozen=True)
class Spectrum(Profile):
    r"""The spectrum of a quantity per mode, a density in $\kappa$ over the shells.

    Its sum over the shells times $\Delta\kappa$ is the average of the quantity, and
    it keeps the component axes.
    """

    field: Field[Spectral]

    @property
    @override
    def inputs(self) -> tuple[Diagnostic, ...]:
        return (self.field,)

    @override
    def compute(self, inputs: Sequence[torch.Tensor], context: Context) -> torch.Tensor:
        return spectra.spectrum(context.shells, inputs[0])


@dataclass(frozen=True)
class Flux(Profile):
    r"""The flux $-\sum_{m' \le m} B(\kappa_{m'}) \, \Delta\kappa$ of a profile $B$.

    The value of shell $m$ belongs to its upper edge $(m + \tfrac12) \, \Delta\kappa$,
    and is positive outward.
    """

    profile: Profile

    @property
    @override
    def inputs(self) -> tuple[Diagnostic, ...]:
        return (self.profile,)

    @override
    def compute(self, inputs: Sequence[torch.Tensor], context: Context) -> torch.Tensor:
        return spectra.flux(context.shells, inputs[0])
