"""Turbulence scales from global diagnostics, with isotropic 3D formulas."""

import math
from dataclasses import dataclass
from typing import override

from specflow.graph.expressions import Composite, Constant, Expression
from specflow.mesh import Mesh
from specflow.numerics.elementwise import InfiniteUnlessPositive
from specflow.numerics.shells import (
    Shells,
    ShellIntegral,
    ShellWavenumbers,
    WithoutShellZero,
)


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
    """The integral length of an energy spectrum."""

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
    r"""The large-eddy time $T_L = L_u / u_\text{rms}$ of an energy spectrum."""

    spectrum: Expression
    shells: Shells

    @override
    def expand(self, mesh: Mesh) -> Expression:
        energy = ShellIntegral(WithoutShellZero(self.spectrum), self.shells)
        return IntegralLength(self.spectrum, self.shells) / RmsVelocity(energy)


@dataclass(frozen=True)
class Resolution(Composite):
    r"""The resolution $\kappa_\text{max} \eta$ of the mesh."""

    dissipation_rate: Expression
    viscosity: float

    @override
    def expand(self, mesh: Mesh) -> Expression:
        largest = 2 * math.pi / mesh.length * mesh.points / 3
        return largest * KolmogorovLength(self.dissipation_rate, self.viscosity)
