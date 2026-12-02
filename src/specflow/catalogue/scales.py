r"""The turbulence scales of the catalogue, scalars of a velocity.

Each takes the velocity, and the viscosity where it needs one, and computes from the
processing scale functions with the average kinetic energy of the fluctuation $k$, the
average dissipation $\varepsilon$ and the energy spectrum as inputs, so that these are
shared by every scale reading them.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import override

import torch

from specflow.catalogue.base import Context, Diagnostic, Field, Scalar, Spectral
from specflow.catalogue.fields import (
    DissipationPhysical,
    FluctuationKineticEnergyPhysical,
    KineticEnergySpectral,
)
from specflow.catalogue.leaves import Constant
from specflow.catalogue.operators import Average, Spectrum
from specflow.processing import scales


@dataclass(frozen=True)
class RmsVelocity(Scalar):
    r"""The rms velocity $u_\text{rms} = \sqrt{2k/3}$."""

    velocity: Field[Spectral]

    @property
    @override
    def inputs(self) -> tuple[Diagnostic, ...]:
        return (_energy(self.velocity),)

    @override
    def compute(self, inputs: Sequence[torch.Tensor], context: Context) -> torch.Tensor:
        return scales.rms_velocity(inputs[0])


@dataclass(frozen=True)
class TaylorMicroscale(Scalar):
    r"""The Taylor microscale $\lambda = \sqrt{15 \nu u_\text{rms}^2 / \varepsilon}$."""

    velocity: Field[Spectral]
    viscosity: Constant

    @property
    @override
    def inputs(self) -> tuple[Diagnostic, ...]:
        return (
            _energy(self.velocity),
            _dissipation(self.velocity, self.viscosity),
            self.viscosity,
        )

    @override
    def compute(self, inputs: Sequence[torch.Tensor], context: Context) -> torch.Tensor:
        return scales.taylor_microscale(*inputs)


@dataclass(frozen=True)
class TaylorReynoldsNumber(Scalar):
    r"""The Taylor Reynolds number $Re_\lambda = u_\text{rms} \lambda / \nu$."""

    velocity: Field[Spectral]
    viscosity: Constant

    @property
    @override
    def inputs(self) -> tuple[Diagnostic, ...]:
        return (
            _energy(self.velocity),
            _dissipation(self.velocity, self.viscosity),
            self.viscosity,
        )

    @override
    def compute(self, inputs: Sequence[torch.Tensor], context: Context) -> torch.Tensor:
        return scales.taylor_reynolds_number(*inputs)


@dataclass(frozen=True)
class KolmogorovLength(Scalar):
    r"""The Kolmogorov length $\eta = (\nu^3 / \varepsilon)^{1/4}$."""

    velocity: Field[Spectral]
    viscosity: Constant

    @property
    @override
    def inputs(self) -> tuple[Diagnostic, ...]:
        return (_dissipation(self.velocity, self.viscosity), self.viscosity)

    @override
    def compute(self, inputs: Sequence[torch.Tensor], context: Context) -> torch.Tensor:
        return scales.kolmogorov_length(*inputs)


@dataclass(frozen=True)
class KolmogorovTime(Scalar):
    r"""The Kolmogorov time $\tau_\eta = (\nu / \varepsilon)^{1/2}$."""

    velocity: Field[Spectral]
    viscosity: Constant

    @property
    @override
    def inputs(self) -> tuple[Diagnostic, ...]:
        return (_dissipation(self.velocity, self.viscosity), self.viscosity)

    @override
    def compute(self, inputs: Sequence[torch.Tensor], context: Context) -> torch.Tensor:
        return scales.kolmogorov_time(*inputs)


@dataclass(frozen=True)
class IntegralLength(Scalar):
    r"""The integral length $L_u$ of the energy spectrum, without its mean."""

    velocity: Field[Spectral]

    @property
    @override
    def inputs(self) -> tuple[Diagnostic, ...]:
        return (_energy_spectrum(self.velocity),)

    @override
    def compute(self, inputs: Sequence[torch.Tensor], context: Context) -> torch.Tensor:
        return scales.integral_length(inputs[0], context.shells.wavenumbers)


@dataclass(frozen=True)
class LargeEddyTime(Scalar):
    r"""The large-eddy time $T_L = L_u / u_\text{rms}$ of the energy spectrum."""

    velocity: Field[Spectral]

    @property
    @override
    def inputs(self) -> tuple[Diagnostic, ...]:
        return (_energy_spectrum(self.velocity),)

    @override
    def compute(self, inputs: Sequence[torch.Tensor], context: Context) -> torch.Tensor:
        return scales.large_eddy_time(inputs[0], context.shells.wavenumbers)


@dataclass(frozen=True)
class Resolution(Scalar):
    r"""The resolution $\kappa_\text{max} \eta$ of the mesh."""

    velocity: Field[Spectral]
    viscosity: Constant

    @property
    @override
    def inputs(self) -> tuple[Diagnostic, ...]:
        return (_dissipation(self.velocity, self.viscosity), self.viscosity)

    @override
    def compute(self, inputs: Sequence[torch.Tensor], context: Context) -> torch.Tensor:
        return scales.resolution(context.mesh, *inputs)


def hit_scales(velocity: Field[Spectral], viscosity: Constant) -> dict[str, Diagnostic]:
    """Return the bundle of the HIT scales of a velocity, by name."""
    return {
        "rms_velocity": RmsVelocity(velocity),
        "taylor_microscale": TaylorMicroscale(velocity, viscosity),
        "taylor_reynolds_number": TaylorReynoldsNumber(velocity, viscosity),
        "kolmogorov_length": KolmogorovLength(velocity, viscosity),
        "kolmogorov_time": KolmogorovTime(velocity, viscosity),
        "integral_length": IntegralLength(velocity),
        "large_eddy_time": LargeEddyTime(velocity),
        "resolution": Resolution(velocity, viscosity),
    }


def _energy(velocity: Field[Spectral]) -> Diagnostic:
    return Average(FluctuationKineticEnergyPhysical(velocity))


def _dissipation(velocity: Field[Spectral], viscosity: Constant) -> Diagnostic:
    return Average(DissipationPhysical(velocity, viscosity))


def _energy_spectrum(velocity: Field[Spectral]) -> Diagnostic:
    return Spectrum(KineticEnergySpectral(velocity))
