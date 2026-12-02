"""The fields of the catalogue, each taking the variable it derives from."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import override

import torch

from specflow.catalogue.base import Context, Diagnostic, Field, Physical, Spectral
from specflow.catalogue.operators import ToPhysical


@dataclass(frozen=True)
class KineticEnergyPhysical(Field[Physical]):
    r"""The kinetic energy $\tfrac12 u_i u_i$ at the mesh points."""

    velocity: Field[Spectral]

    @property
    @override
    def space(self) -> type[Physical]:
        return Physical

    @property
    @override
    def inputs(self) -> tuple[Diagnostic, ...]:
        return (ToPhysical(self.velocity),)

    @override
    def compute(self, inputs: Sequence[torch.Tensor], context: Context) -> torch.Tensor:
        component_axis = -context.mesh.dimension - 1
        return inputs[0].square().sum(dim=component_axis).mul_(0.5)


@dataclass(frozen=True)
class KineticEnergySpectral(Field[Spectral]):
    r"""The kinetic energy per mode, $\tfrac12 |\hat u_i|^2$."""

    velocity: Field[Spectral]

    @property
    @override
    def space(self) -> type[Spectral]:
        return Spectral

    @property
    @override
    def inputs(self) -> tuple[Diagnostic, ...]:
        return (self.velocity,)

    @override
    def compute(self, inputs: Sequence[torch.Tensor], context: Context) -> torch.Tensor:
        component_axis = -context.mesh.dimension - 1
        return inputs[0].abs().square_().sum(dim=component_axis).mul_(0.5)


@dataclass(frozen=True)
class BudgetSpectral(Field[Spectral]):
    r"""The budget per mode $\mathrm{Re}(\hat u_i^* \hat c_i)$ of a contribution $c$.

    Its average is the contribution's share of the rate of change of the kinetic
    energy, and its spectrum the contribution's budget spectrum.
    """

    velocity: Field[Spectral]
    contribution: Field[Spectral]

    @property
    @override
    def space(self) -> type[Spectral]:
        return Spectral

    @property
    @override
    def inputs(self) -> tuple[Diagnostic, ...]:
        return (self.velocity, self.contribution)

    @override
    def compute(self, inputs: Sequence[torch.Tensor], context: Context) -> torch.Tensor:
        component_axis = -context.mesh.dimension - 1
        product_spectral = torch.mul(inputs[0].conj(), inputs[1])
        return product_spectral.real.sum(dim=component_axis)
