"""Energy and budget spectra of spectral fields, binned into shells."""

from dataclasses import dataclass
from typing import override

from specflow.graph.expressions import Composite, Expression
from specflow.mesh import Mesh
from specflow.numerics.component_axes import RealInner, SquaredNormVector
from specflow.numerics.shells import Shells, ShellSum


@dataclass(frozen=True)
class EnergySpectrum(Composite):
    r"""The energy spectrum $E(\kappa_m)$, of $\tfrac12 |\hat u_i|^2$."""

    velocity_spectral: Expression
    shells: Shells

    @override
    def expand(self, mesh: Mesh) -> Expression:
        return 0.5 * ShellSum(SquaredNormVector(self.velocity_spectral), self.shells)


@dataclass(frozen=True)
class BudgetSpectrum(Composite):
    r"""The budget spectrum $B(\kappa_m)$ of a spectral contribution $c$."""

    velocity_spectral: Expression
    contribution_spectral: Expression
    shells: Shells

    @override
    def expand(self, mesh: Mesh) -> Expression:
        density_spectral = RealInner(self.velocity_spectral, self.contribution_spectral)
        return ShellSum(density_spectral, self.shells)
