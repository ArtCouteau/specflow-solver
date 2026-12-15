"""Triadic transfers of energy between bands of shells."""

from dataclasses import dataclass
from typing import override

from specflow.graph.expressions import Composite, Expression, Stack
from specflow.mesh import Mesh
from specflow.numerics.components import Outer, RealInner
from specflow.numerics.dealiasing import QuadraticDealiasing
from specflow.numerics.shells import BandMask, ShellSum
from specflow.numerics.spectral import Divergence


@dataclass(frozen=True)
class ShellToShellTransfer(Composite):
    r"""The transfer $T(\kappa_m|Q)$ into each shell from each band $Q$."""

    velocity_spectral: Expression
    bands: tuple[int, ...]
    dealiasing: type[QuadraticDealiasing]

    @override
    def expand(self, mesh: Mesh) -> Expression:
        rows: list[Expression] = []
        for lower, upper in zip(self.bands[:-1], self.bands[1:], strict=True):
            band_spectral = self.velocity_spectral * BandMask(lower, upper)
            flux_spectral = self.dealiasing(
                band_spectral, self.velocity_spectral, Outer
            )
            rows.append(
                ShellSum(RealInner(self.velocity_spectral, -Divergence(flux_spectral)))
            )
        return Stack(tuple(rows), axes_after=1)
