r"""Energy and budget spectra of spectral fields, binned into shells.

A spectrum is a density in $\kappa$ on the last axis of the ``Shells`` of a mesh, so
that its sum over the shells times $\Delta\kappa$ is the mean it splits; it keeps the
leading axes.
"""

from dataclasses import dataclass
from typing import override

from specflow.graph.expressions import Composite, Expression
from specflow.mesh import Mesh
from specflow.numerics.operations import RealInner, SquaredNormVector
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
    r"""The budget spectrum $B(\kappa_m)$ of a spectral contribution $c$.

    It splits $\mathrm{Re}(\hat u_i^* \hat c_i)$, so that its shell integral is the
    contribution's share of the rate of change of the kinetic energy.
    """

    velocity_spectral: Expression
    contribution_spectral: Expression
    shells: Shells

    @override
    def expand(self, mesh: Mesh) -> Expression:
        density_spectral = RealInner(self.velocity_spectral, self.contribution_spectral)
        return ShellSum(density_spectral, self.shells)
