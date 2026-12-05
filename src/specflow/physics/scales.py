r"""Turbulence scales from global diagnostics, with isotropic 3D formulas.

The scales are functions of tensors, such as the kinetic energy of the fluctuation
$k$, the dissipation rate $\varepsilon$ and the viscosity $\nu$, and broadcast over
their leading axes. They use $u_\text{rms} = \sqrt{2k/3}$, and a scale that divides by
the dissipation rate is infinite where the dissipation rate is not positive.
"""

import math
from dataclasses import dataclass
from typing import override

import torch

from specflow.expressions import Composite, Expression
from specflow.mesh import Mesh
from specflow.numerics.operations import Constant, InfiniteUnlessPositive
from specflow.numerics.shells import (
    Shells,
    ShellIntegral,
    ShellWavenumbers,
    WithoutShellZero,
)


def rms_velocity(fluctuation_kinetic_energy: torch.Tensor) -> torch.Tensor:
    r"""Return the rms velocity $u_\text{rms} = \sqrt{2k/3}$."""
    return fluctuation_kinetic_energy.mul(2 / 3).sqrt_()


def taylor_microscale(
    fluctuation_kinetic_energy: torch.Tensor,
    dissipation_rate: torch.Tensor,
    viscosity: torch.Tensor | float,
) -> torch.Tensor:
    r"""Return the Taylor microscale.

    It is $\lambda = \sqrt{15 \nu u_\text{rms}^2 / \varepsilon}$.
    """
    ratio = viscosity / dissipation_rate
    squared = ratio * rms_velocity(fluctuation_kinetic_energy).square_()
    return _dissipative(dissipation_rate, squared.mul_(15).sqrt_())


def taylor_reynolds_number(
    fluctuation_kinetic_energy: torch.Tensor,
    dissipation_rate: torch.Tensor,
    viscosity: torch.Tensor | float,
) -> torch.Tensor:
    r"""Return the Reynolds number $Re_\lambda = u_\text{rms} \lambda / \nu$."""
    microscale = taylor_microscale(
        fluctuation_kinetic_energy, dissipation_rate, viscosity
    )
    product = microscale.mul_(rms_velocity(fluctuation_kinetic_energy))
    return _dissipative(dissipation_rate, product.div_(viscosity))


def kolmogorov_length(
    dissipation_rate: torch.Tensor, viscosity: torch.Tensor | float
) -> torch.Tensor:
    r"""Return the Kolmogorov length $\eta = (\nu^3 / \varepsilon)^{1/4}$."""
    return _dissipative(dissipation_rate, (viscosity**3 / dissipation_rate).pow_(0.25))


def kolmogorov_time(
    dissipation_rate: torch.Tensor, viscosity: torch.Tensor | float
) -> torch.Tensor:
    r"""Return the Kolmogorov time $\tau_\eta = (\nu / \varepsilon)^{1/2}$."""
    return _dissipative(dissipation_rate, (viscosity / dissipation_rate).sqrt_())


def integral_length(
    spectrum: torch.Tensor, shell_wavenumbers: torch.Tensor
) -> torch.Tensor:
    r"""Return the integral length of an energy spectrum on its shell centres.

    It is $L_u = \frac{\pi}{2 u_\text{rms}^2} \sum_{m \ge 1} E(\kappa_m) / \kappa_m \,
    \Delta\kappa$, with $u_\text{rms}$ from the same shells, so that the mean in shell 0
    is left out.
    """
    width = shell_wavenumbers[1]
    fluctuation = spectrum[..., 1:]
    weighted = (fluctuation / shell_wavenumbers[1:]).sum(-1).mul_(width)
    squared = rms_velocity(_shell_energy(fluctuation, width)).square_()
    return weighted.div_(squared).mul_(math.pi / 2)


def large_eddy_time(
    spectrum: torch.Tensor, shell_wavenumbers: torch.Tensor
) -> torch.Tensor:
    r"""Return the large-eddy time $T_L = L_u / u_\text{rms}$ of an energy spectrum.

    $u_\text{rms}$ comes from the shells $m \ge 1$, as in the integral length.
    """
    energy = _shell_energy(spectrum[..., 1:], shell_wavenumbers[1])
    return integral_length(spectrum, shell_wavenumbers).div_(rms_velocity(energy))


def resolution(
    mesh: Mesh, dissipation_rate: torch.Tensor, viscosity: torch.Tensor | float
) -> torch.Tensor:
    r"""Return the resolution $\kappa_\text{max} \eta$ of a mesh.

    $\kappa_\text{max} = \frac{2 \pi}{L} \frac{N}{3}$ is the largest wavenumber the
    spherical 2/3 truncation keeps.
    """
    largest = 2 * math.pi / mesh.length * mesh.points / 3
    return kolmogorov_length(dissipation_rate, viscosity).mul_(largest)


def _shell_energy(spectrum: torch.Tensor, width: torch.Tensor) -> torch.Tensor:
    return spectrum.sum(-1).mul_(width)


def _dissipative(dissipation_rate: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return scale.masked_fill_(dissipation_rate <= 0, math.inf)


@dataclass(frozen=True)
class RmsVelocity(Composite):
    r"""The rms velocity $u_\text{rms} = \sqrt{2k/3}$."""

    fluctuation_kinetic_energy: Expression

    @override
    def expand(self, mesh: Mesh) -> Expression:
        return (2 / 3 * self.fluctuation_kinetic_energy) ** 0.5


@dataclass(frozen=True)
class TaylorMicroscale(Composite):
    r"""The Taylor microscale $\lambda = \sqrt{15 \nu u_\text{rms}^2 / \varepsilon}$."""

    fluctuation_kinetic_energy: Expression
    dissipation_rate: Expression
    viscosity: float

    @override
    def expand(self, mesh: Mesh) -> Expression:
        ratio = self.viscosity / self.dissipation_rate
        squared = ratio * RmsVelocity(self.fluctuation_kinetic_energy) ** 2
        return InfiniteUnlessPositive((15 * squared) ** 0.5, self.dissipation_rate)


@dataclass(frozen=True)
class TaylorReynoldsNumber(Composite):
    r"""The Reynolds number $Re_\lambda = u_\text{rms} \lambda / \nu$."""

    fluctuation_kinetic_energy: Expression
    dissipation_rate: Expression
    viscosity: float

    @override
    def expand(self, mesh: Mesh) -> Expression:
        energy, dissipation = self.fluctuation_kinetic_energy, self.dissipation_rate
        microscale = TaylorMicroscale(energy, dissipation, self.viscosity)
        product = microscale * RmsVelocity(energy)
        return InfiniteUnlessPositive(product / Constant(self.viscosity), dissipation)


@dataclass(frozen=True)
class KolmogorovLength(Composite):
    r"""The Kolmogorov length $\eta = (\nu^3 / \varepsilon)^{1/4}$."""

    dissipation_rate: Expression
    viscosity: float

    @override
    def expand(self, mesh: Mesh) -> Expression:
        length = (self.viscosity**3 / self.dissipation_rate) ** 0.25
        return InfiniteUnlessPositive(length, self.dissipation_rate)


@dataclass(frozen=True)
class KolmogorovTime(Composite):
    r"""The Kolmogorov time $\tau_\eta = (\nu / \varepsilon)^{1/2}$."""

    dissipation_rate: Expression
    viscosity: float

    @override
    def expand(self, mesh: Mesh) -> Expression:
        time = (self.viscosity / self.dissipation_rate) ** 0.5
        return InfiniteUnlessPositive(time, self.dissipation_rate)


@dataclass(frozen=True)
class IntegralLength(Composite):
    r"""The integral length of an energy spectrum.

    It is $L_u = \frac{\pi}{2 u_\text{rms}^2} \sum_{m \ge 1} E(\kappa_m) / \kappa_m \,
    \Delta\kappa$, with $u_\text{rms}$ from the same shells, so that the mean in shell 0
    is left out.
    """

    spectrum: Expression
    shells: Shells

    @override
    def expand(self, mesh: Mesh) -> Expression:
        fluctuation = WithoutShellZero(self.spectrum)
        wavenumbers = WithoutShellZero(ShellWavenumbers(self.shells))
        weighted = ShellIntegral(fluctuation / wavenumbers, self.shells)
        energy = ShellIntegral(fluctuation, self.shells)
        return math.pi / 2 * (weighted / RmsVelocity(energy) ** 2)


@dataclass(frozen=True)
class LargeEddyTime(Composite):
    r"""The large-eddy time $T_L = L_u / u_\text{rms}$ of an energy spectrum.

    $u_\text{rms}$ comes from the shells $m \ge 1$, as in the integral length.
    """

    spectrum: Expression
    shells: Shells

    @override
    def expand(self, mesh: Mesh) -> Expression:
        energy = ShellIntegral(WithoutShellZero(self.spectrum), self.shells)
        return IntegralLength(self.spectrum, self.shells) / RmsVelocity(energy)


@dataclass(frozen=True)
class Resolution(Composite):
    r"""The resolution $\kappa_\text{max} \eta$ of the mesh.

    $\kappa_\text{max} = \frac{2 \pi}{L} \frac{N}{3}$ is the largest wavenumber the
    spherical 2/3 truncation keeps.
    """

    dissipation_rate: Expression
    viscosity: float

    @override
    def expand(self, mesh: Mesh) -> Expression:
        largest = 2 * math.pi / mesh.length * mesh.points / 3
        return largest * KolmogorovLength(self.dissipation_rate, self.viscosity)
