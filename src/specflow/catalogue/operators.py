"""The operators of the catalogue: functions of a field."""

from collections.abc import Sequence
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
from specflow.processing import spectra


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
