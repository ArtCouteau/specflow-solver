"""Energy and budget spectra of spectral fields, binned into shells."""

from dataclasses import dataclass
from typing import override

from specflow.graph.expressions import Composite, Expression
from specflow.mesh import Mesh
from specflow.numerics.components import Outer, RealInner, SquaredNormVector
from specflow.numerics.elementwise import Conjugate, RealPart, SquaredNormScalar
from specflow.numerics.geometry import WavenumbersSquared
from specflow.numerics.shells import ShellSum
from specflow.physics.kinematics import VorticitySpectral


@dataclass(frozen=True)
class EnergySpectrum(Composite):
    r"""The energy spectrum $E(\kappa_m)$, of $\tfrac12 |\hat u_i|^2$."""

    velocity_spectral: Expression

    @override
    def expand(self, mesh: Mesh) -> Expression:
        return 0.5 * ShellSum(SquaredNormVector(self.velocity_spectral))


@dataclass(frozen=True)
class BudgetSpectrum(Composite):
    r"""The budget spectrum $B(\kappa_m)$ of a spectral contribution $c$."""

    velocity_spectral: Expression
    contribution_spectral: Expression

    @override
    def expand(self, mesh: Mesh) -> Expression:
        density_spectral = RealInner(self.velocity_spectral, self.contribution_spectral)
        return ShellSum(density_spectral)


@dataclass(frozen=True)
class EnstrophySpectrum(Composite):
    r"""The enstrophy spectrum $\Omega(\kappa_m)$, of $\tfrac12 |\hat\omega|^2$."""

    velocity_spectral: Expression

    @override
    def expand(self, mesh: Mesh) -> Expression:
        vorticity_spectral = VorticitySpectral(self.velocity_spectral)
        if mesh.dimension == 3:
            return 0.5 * ShellSum(SquaredNormVector(vorticity_spectral))
        return 0.5 * ShellSum(SquaredNormScalar(vorticity_spectral))


@dataclass(frozen=True)
class EnstrophyBudgetSpectrum(Composite):
    r"""The enstrophy budget $\kappa^2 \mathrm{Re}(\hat u_i^* \hat c_i)$ per shell.

    The $\kappa^2$-weighted twin of `BudgetSpectrum`, for a spectral
    contribution $c$ to the tendency of a solenoidal velocity.
    """

    velocity_spectral: Expression
    contribution_spectral: Expression

    @override
    def expand(self, mesh: Mesh) -> Expression:
        density_spectral = RealInner(self.velocity_spectral, self.contribution_spectral)
        return ShellSum(density_spectral * WavenumbersSquared())


@dataclass(frozen=True)
class HelicitySpectrum(Composite):
    r"""The helicity spectrum $H(\kappa_m)$ of $\tfrac12 \langle u_i \omega_i \rangle$.

    In 3D, with $|H(\kappa_m)| \le \kappa_m E(\kappa_m)$ shell by shell.
    """

    velocity_spectral: Expression

    @override
    def expand(self, mesh: Mesh) -> Expression:
        vorticity_spectral = VorticitySpectral(self.velocity_spectral)
        density_spectral = RealInner(self.velocity_spectral, vorticity_spectral)
        return 0.5 * ShellSum(density_spectral)


@dataclass(frozen=True)
class ReynoldsStressSpectrum(Composite):
    r"""The Reynolds-stress spectrum $\mathrm{Re}(\hat u_i^* \hat u_j)$ per shell."""

    velocity_spectral: Expression

    @override
    def expand(self, mesh: Mesh) -> Expression:
        product_spectral = Outer(
            Conjugate(self.velocity_spectral), self.velocity_spectral
        )
        return ShellSum(RealPart(product_spectral))
