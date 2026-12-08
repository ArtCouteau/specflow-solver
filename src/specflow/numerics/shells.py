r"""Shells of integer wavenumbers, and the flux and shell integral of a spectrum.

Shell $m$ holds the wavenumbers with $\mathrm{round}(|n|) = m$, and shell 0 holds the
mean alone. A spectrum is a density in $\kappa$ on a last axis of shells, so that its
sum over the shells times $\Delta\kappa$ is the mean it splits; it keeps the leading
axes.
"""

import math
from dataclasses import dataclass
from typing import override

import torch

from specflow.graph.expressions import Expression, Operation
from specflow.mesh import Mesh


@dataclass(frozen=True)
class Shells:
    r"""The shells of integer wavenumbers, up to the corners of a mesh.

    A mesh has $\mathrm{round}(\sqrt{d} \, N / 2) + 1$ shells of width
    $\Delta\kappa = 2 \pi / L$. Any two ``Shells()`` are equal, and each computes its
    bins from the mesh it is given.
    """

    def width(self, mesh: Mesh) -> float:
        r"""Return the shell width $\Delta\kappa$."""
        return 2 * math.pi / mesh.length

    def indices(self, mesh: Mesh) -> torch.Tensor:
        r"""Return the shell $\mathrm{round}(|n|)$ of each local wavenumber."""
        squared = mesh.integer_wavenumbers.square().sum(dim=0).to(mesh.dtype)
        return squared.sqrt_().round_().to(torch.int64)

    def centres(self, mesh: Mesh) -> torch.Tensor:
        r"""Return the shell centres $\kappa_m = m \, \Delta\kappa$."""
        count = round(math.sqrt(mesh.dimension) * mesh.points / 2) + 1
        centres = torch.arange(count, dtype=mesh.dtype, device=mesh.device)
        return centres.mul_(self.width(mesh))

    def counts(self, mesh: Mesh) -> torch.Tensor:
        """Return the number of modes in each shell, over all the wavenumbers."""
        modes = mesh.parseval_weights.to(torch.int64)
        count = len(self.centres(mesh))
        return mesh.decomposition.binned_sum(modes, self.indices(mesh), count)


@dataclass(frozen=True)
class ShellSum(Operation):
    r"""The spectrum $\frac{1}{\Delta\kappa} \sum_{\mathrm{round}(|n|) = m} f(n)$.

    It bins the Parseval sum of one value per wavenumber, which must satisfy
    $f(-n) = f(n)$, into the shells, so that its shell integral is the Parseval sum.
    """

    field_spectral: Expression
    shells: Shells

    @override
    def compute(self, mesh: Mesh, field_spectral: torch.Tensor) -> torch.Tensor:
        totals = mesh.decomposition.binned_sum(
            field_spectral * mesh.parseval_weights,
            self.shells.indices(mesh),
            len(self.shells.centres(mesh)),
        )
        return totals.div_(self.shells.width(mesh))


@dataclass(frozen=True)
class ShellIntegral(Operation):
    r"""The shell integral $\sum_m B(\kappa_m) \, \Delta\kappa$ of a spectrum.

    It is the mean the spectrum splits.
    """

    spectrum: Expression
    shells: Shells

    @override
    def compute(self, mesh: Mesh, spectrum: torch.Tensor) -> torch.Tensor:
        return spectrum.sum(dim=-1).mul_(self.shells.width(mesh))


@dataclass(frozen=True)
class SpectralFlux(Operation):
    r"""The flux $\Pi(\kappa_m) = -\sum_{m' \le m} B(\kappa_{m'})\,\Delta\kappa$.

    $B$ is a budget spectrum. The value of shell $m$ belongs to its upper edge
    $(m + \tfrac12) \, \Delta\kappa$, and is positive outward.
    """

    spectrum: Expression
    shells: Shells

    @override
    def compute(self, mesh: Mesh, spectrum: torch.Tensor) -> torch.Tensor:
        return spectrum.cumsum(dim=-1).mul_(-self.shells.width(mesh))


@dataclass(frozen=True)
class WithoutShellZero(Operation):
    r"""The values of the shells $m \ge 1$ of a spectrum, without the mean's shell 0."""

    spectrum: Expression

    @override
    def compute(self, mesh: Mesh, spectrum: torch.Tensor) -> torch.Tensor:
        return spectrum[..., 1:]


@dataclass(frozen=True)
class ShellWavenumbers(Operation):
    r"""The shell centres $\kappa_m$."""

    shells: Shells

    @override
    def compute(self, mesh: Mesh) -> torch.Tensor:
        return self.shells.centres(mesh)


@dataclass(frozen=True)
class ShellCounts(Operation):
    """The number of modes in each shell, over the full set of wavenumbers."""

    shells: Shells

    @override
    def compute(self, mesh: Mesh) -> torch.Tensor:
        return self.shells.counts(mesh)
