"""Turbulence scales from global diagnostics, as formulas of isotropic 3D turbulence."""

import math
from dataclasses import dataclass
from typing import override

from specflow.graph.expressions import Composite, Constant, Expression
from specflow.graph.requests import Coordinate, Diagnostic
from specflow.mesh import Mesh
from specflow.numerics.shells import (
    ShellIntegral,
    ShellWavenumbers,
    WithoutShellZero,
)
from specflow.numerics.spectral import band_edge


@dataclass(frozen=True)
class ComponentRmsVelocity(Composite):
    r"""The rms of one velocity component, $\sqrt{2k/3}$, in isotropic 3D turbulence."""

    fluctuation_kinetic_energy: Expression

    @override
    def expand(self, mesh: Mesh) -> Expression:
        return (2 / 3 * self.fluctuation_kinetic_energy) ** 0.5


@dataclass(frozen=True)
class TaylorMicroscale(Diagnostic):
    r"""The Taylor microscale $\lambda = \sqrt{15 \nu u_\text{rms}^2 / \varepsilon}$.

    Infinite at zero dissipation when the energy is positive, and NaN when both
    are zero; a negative dissipation is unphysical.
    """

    fluctuation_kinetic_energy: Expression
    dissipation_rate: Expression
    viscosity: float

    @override
    def expand(self, mesh: Mesh) -> Expression:
        ratio = self.viscosity / self.dissipation_rate
        squared = ratio * ComponentRmsVelocity(self.fluctuation_kinetic_energy) ** 2
        return (15 * squared) ** 0.5

    @override
    def label(self) -> str:
        return r"$\lambda$"

    @override
    def coordinates(self, mesh: Mesh) -> tuple[Coordinate, ...]:
        return ()


@dataclass(frozen=True)
class TaylorReynoldsNumber(Diagnostic):
    r"""The Reynolds number $Re_\lambda = u_\text{rms} \lambda / \nu$.

    Infinite at zero dissipation when the energy is positive, and NaN when both
    are zero; a negative dissipation is unphysical.
    """

    fluctuation_kinetic_energy: Expression
    dissipation_rate: Expression
    viscosity: float

    @override
    def expand(self, mesh: Mesh) -> Expression:
        energy, dissipation = self.fluctuation_kinetic_energy, self.dissipation_rate
        microscale = TaylorMicroscale(energy, dissipation, self.viscosity)
        product = microscale * ComponentRmsVelocity(energy)
        return product / Constant(self.viscosity)

    @override
    def label(self) -> str:
        return r"$Re_\lambda$"

    @override
    def coordinates(self, mesh: Mesh) -> tuple[Coordinate, ...]:
        return ()


@dataclass(frozen=True)
class KolmogorovLength(Diagnostic):
    r"""The Kolmogorov length $\eta = (\nu^3 / \varepsilon)^{1/4}$.

    Infinite at zero dissipation; a negative dissipation is unphysical.
    """

    dissipation_rate: Expression
    viscosity: float

    @override
    def expand(self, mesh: Mesh) -> Expression:
        length = (self.viscosity**3 / self.dissipation_rate) ** 0.25
        return length

    @override
    def label(self) -> str:
        return r"$\eta$"

    @override
    def coordinates(self, mesh: Mesh) -> tuple[Coordinate, ...]:
        return ()


@dataclass(frozen=True)
class KolmogorovTime(Diagnostic):
    r"""The Kolmogorov time $\tau_\eta = (\nu / \varepsilon)^{1/2}$.

    Infinite at zero dissipation; a negative dissipation is unphysical.
    """

    dissipation_rate: Expression
    viscosity: float

    @override
    def expand(self, mesh: Mesh) -> Expression:
        time = (self.viscosity / self.dissipation_rate) ** 0.5
        return time

    @override
    def label(self) -> str:
        return r"$\tau_\eta$"

    @override
    def coordinates(self, mesh: Mesh) -> tuple[Coordinate, ...]:
        return ()


@dataclass(frozen=True)
class IntegralLength(Diagnostic):
    """The integral length of an energy spectrum."""

    spectrum: Expression

    @override
    def expand(self, mesh: Mesh) -> Expression:
        fluctuation = WithoutShellZero(self.spectrum)
        wavenumbers = WithoutShellZero(ShellWavenumbers())
        weighted = ShellIntegral(fluctuation / wavenumbers)
        energy = ShellIntegral(fluctuation)
        return math.pi / 2 * (weighted / ComponentRmsVelocity(energy) ** 2)

    @override
    def label(self) -> str:
        return r"$L_u$"

    @override
    def coordinates(self, mesh: Mesh) -> tuple[Coordinate, ...]:
        return ()


@dataclass(frozen=True)
class LargeEddyTime(Diagnostic):
    r"""The large-eddy time $T_L = L_u / u_\text{rms}$ of an energy spectrum."""

    spectrum: Expression

    @override
    def expand(self, mesh: Mesh) -> Expression:
        energy = ShellIntegral(WithoutShellZero(self.spectrum))
        return IntegralLength(self.spectrum) / ComponentRmsVelocity(energy)

    @override
    def label(self) -> str:
        return r"$T_L$"

    @override
    def coordinates(self, mesh: Mesh) -> tuple[Coordinate, ...]:
        return ()


@dataclass(frozen=True)
class Resolution(Diagnostic):
    r"""The resolution $\kappa_\text{max} \eta$ of the band $|n| < r N / 2$.

    $r$ is ``radius``, that of the dealiased product of advection.
    """

    dissipation_rate: Expression
    viscosity: float
    radius: float

    @override
    def expand(self, mesh: Mesh) -> Expression:
        largest = band_edge(self.radius, mesh.points, mesh.length)
        return largest * KolmogorovLength(self.dissipation_rate, self.viscosity)

    @override
    def label(self) -> str:
        return r"$\kappa_\mathrm{max} \eta$"

    @override
    def coordinates(self, mesh: Mesh) -> tuple[Coordinate, ...]:
        return ()
