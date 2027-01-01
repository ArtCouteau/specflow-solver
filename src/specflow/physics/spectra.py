"""Energy, budget and variance spectra of fields, binned into shells."""

from dataclasses import dataclass
from typing import override

from specflow.graph.expressions import Expression
from specflow.graph.requests import Coordinate, Diagnostic
from specflow.mesh import Mesh
from specflow.numerics.components import (
    Outer,
    RealInner,
    SquaredNormVector,
    SymmetricComponents,
    symmetric_coordinate,
)
from specflow.numerics.elementwise import Conjugate, RealPart, SquaredNormScalar
from specflow.numerics.geometry import WavenumbersSquared
from specflow.numerics.shells import WAVENUMBER, ShellSum
from specflow.numerics.spectral import RemoveMean, ToSpectral
from specflow.physics.kinematics import VorticitySpectral


@dataclass(frozen=True)
class EnergySpectrum(Diagnostic):
    r"""The energy spectrum $E(\kappa_m)$, of $\tfrac12 |\hat u_i|^2$."""

    velocity_spectral: Expression

    @override
    def expand(self, mesh: Mesh) -> Expression:
        return 0.5 * ShellSum(SquaredNormVector(self.velocity_spectral))

    @override
    def label(self) -> str:
        return r"$E(\kappa)$"

    @override
    def coordinates(self, mesh: Mesh) -> tuple[Coordinate, ...]:
        return (WAVENUMBER,)


@dataclass(frozen=True)
class BudgetSpectrum(Diagnostic):
    r"""The budget spectrum $B(\kappa_m)$ of a spectral contribution $c$."""

    velocity_spectral: Expression
    contribution_spectral: Expression

    @override
    def expand(self, mesh: Mesh) -> Expression:
        density_spectral = RealInner(self.velocity_spectral, self.contribution_spectral)
        return ShellSum(density_spectral)

    @override
    def label(self) -> str:
        return r"$B(\kappa)$"

    @override
    def coordinates(self, mesh: Mesh) -> tuple[Coordinate, ...]:
        return (WAVENUMBER,)


@dataclass(frozen=True)
class EnstrophySpectrum(Diagnostic):
    r"""The enstrophy spectrum $\Omega(\kappa_m)$, of $\tfrac12 |\hat\omega|^2$."""

    velocity_spectral: Expression

    @override
    def expand(self, mesh: Mesh) -> Expression:
        vorticity_spectral = VorticitySpectral(self.velocity_spectral)
        if mesh.dimension == 3:
            return 0.5 * ShellSum(SquaredNormVector(vorticity_spectral))
        return 0.5 * ShellSum(SquaredNormScalar(vorticity_spectral))

    @override
    def label(self) -> str:
        return r"$\Omega(\kappa)$"

    @override
    def coordinates(self, mesh: Mesh) -> tuple[Coordinate, ...]:
        return (WAVENUMBER,)


@dataclass(frozen=True)
class EnstrophyBudgetSpectrum(Diagnostic):
    r"""The enstrophy budget $\kappa^2 \mathrm{Re}(\hat u_i^* \hat c_i)$ per shell.

    The $\kappa^2$-weighted twin of ``BudgetSpectrum``, for a spectral
    contribution $c$ to the tendency of a solenoidal velocity.
    """

    velocity_spectral: Expression
    contribution_spectral: Expression

    @override
    def expand(self, mesh: Mesh) -> Expression:
        density_spectral = RealInner(self.velocity_spectral, self.contribution_spectral)
        return ShellSum(density_spectral * WavenumbersSquared())

    @override
    def label(self) -> str:
        return r"$\kappa^2 B(\kappa)$"

    @override
    def coordinates(self, mesh: Mesh) -> tuple[Coordinate, ...]:
        return (WAVENUMBER,)


@dataclass(frozen=True)
class HelicitySpectrum(Diagnostic):
    r"""The helicity spectrum $H(\kappa_m)$ of $\tfrac12 \langle u_i \omega_i \rangle$.

    In 3D, with $|H(\kappa_m)| \le \kappa_m E(\kappa_m)$ shell by shell.
    """

    velocity_spectral: Expression

    @override
    def expand(self, mesh: Mesh) -> Expression:
        vorticity_spectral = VorticitySpectral(self.velocity_spectral)
        density_spectral = RealInner(self.velocity_spectral, vorticity_spectral)
        return 0.5 * ShellSum(density_spectral)

    @override
    def label(self) -> str:
        return r"$H(\kappa)$"

    @override
    def coordinates(self, mesh: Mesh) -> tuple[Coordinate, ...]:
        return (WAVENUMBER,)


@dataclass(frozen=True)
class ReynoldsStressSpectrum(Diagnostic):
    r"""The spectrum of $\mathrm{Re}(\hat u_i^* \hat u_j)$ at ``symmetric_pairs``."""

    velocity_spectral: Expression

    @override
    def expand(self, mesh: Mesh) -> Expression:
        product_spectral = Outer(
            Conjugate(self.velocity_spectral), self.velocity_spectral
        )
        return ShellSum(RealPart(SymmetricComponents(product_spectral)))

    @override
    def label(self) -> str:
        return r"$R_{ij}(\kappa)$"

    @override
    def coordinates(self, mesh: Mesh) -> tuple[Coordinate, ...]:
        return (symmetric_coordinate(mesh.dimension), WAVENUMBER)


@dataclass(frozen=True)
class VarianceSpectrum(Diagnostic):
    r"""The spectrum of the variance $\langle f'^2 \rangle$ of a scalar field.

    Its shell integral misses the Nyquist content of ``field_physical``, which
    ``ToSpectral`` drops, so for a nonlinear function at the mesh points it falls
    short of $\langle f'^2 \rangle$ at the mesh points.
    """

    field_physical: Expression

    @override
    def expand(self, mesh: Mesh) -> Expression:
        fluctuation_spectral = RemoveMean(ToSpectral(self.field_physical))
        return ShellSum(SquaredNormScalar(fluctuation_spectral))

    @override
    def label(self) -> str:
        return r"$S_{f'}(\kappa)$"

    @override
    def coordinates(self, mesh: Mesh) -> tuple[Coordinate, ...]:
        return (WAVENUMBER,)


@dataclass(frozen=True)
class MeanViscosityBudgetSpectrum(Diagnostic):
    r"""The budget $-2 \langle\nu\rangle \Omega(\kappa_m)$ of the mean viscosity.

    The part of the viscous budget of a stress $2 \nu S_{ij}$ that a Newtonian
    fluid of viscosity $\langle\nu\rangle$ would dissipate; the viscous budget
    minus it is the transfer by $\nu'$. The split is exact when the stress's
    filter is 1 wherever the solenoidal velocity has content, since
    $\partial_j (2 \langle\nu\rangle S_{ij})$ is then
    $-\langle\nu\rangle \kappa^2 \hat u_i$; under a smoothing filter $F$ of the
    part $\nu_e$ of the viscosity, $(1 - F) \langle\nu_e\rangle \kappa^2$ would
    fall into the fluctuating part. ``mean_viscosity`` is an expression of the
    state.
    """

    velocity_spectral: Expression
    mean_viscosity: Expression

    @override
    def expand(self, mesh: Mesh) -> Expression:
        return -2 * self.mean_viscosity * EnstrophySpectrum(self.velocity_spectral)

    @override
    def label(self) -> str:
        return r"$-2 \langle\nu\rangle \Omega(\kappa)$"

    @override
    def coordinates(self, mesh: Mesh) -> tuple[Coordinate, ...]:
        return (WAVENUMBER,)


@dataclass(frozen=True)
class RelativeSpectrum(Diagnostic):
    r"""A function of the shell wavenumber over a rate, $f(\kappa_m) / r$."""

    function: Expression
    rate: Expression
    symbol: str

    @override
    def expand(self, mesh: Mesh) -> Expression:
        return self.function / self.rate

    @override
    def label(self) -> str:
        return self.symbol

    @override
    def coordinates(self, mesh: Mesh) -> tuple[Coordinate, ...]:
        return (WAVENUMBER,)
