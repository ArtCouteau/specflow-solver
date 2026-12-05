r"""Shells of integer wavenumbers, and the flux and shell integral of a spectrum.

Shell $m$ holds the wavenumbers with $\mathrm{round}(|n|) = m$, and shell 0 holds the
mean alone. A spectrum is a density in $\kappa$ on a last axis of shells, so that its
sum over the shells times $\Delta\kappa$ is the mean it splits; it keeps the leading
axes.
"""

import math
from dataclasses import dataclass, field
from typing import override

import torch

from specflow.expressions import Expression, Operation
from specflow.mesh import Mesh


@dataclass(frozen=True, eq=False)
class Shells:
    r"""The shells of a mesh, up to its corners.

    There are $\mathrm{round}(\sqrt{d} \, N / 2) + 1$ shells of width
    $\Delta\kappa = 2 \pi / L$. ``indices`` holds the shell of each local wavenumber,
    ``wavenumbers`` the centres $\kappa_m = m \, \Delta\kappa$, and ``counts`` the
    number of modes in each shell over the full set of wavenumbers.
    """

    mesh: Mesh
    width: float = field(init=False)
    indices: torch.Tensor = field(init=False, repr=False)
    wavenumbers: torch.Tensor = field(init=False, repr=False)
    counts: torch.Tensor = field(init=False, repr=False)

    def __post_init__(self) -> None:
        mesh = self.mesh
        width = 2 * math.pi / mesh.length
        count = round(math.sqrt(mesh.dimension) * mesh.points / 2) + 1
        magnitudes = mesh.wavenumbers_squared.div(width**2).sqrt_()
        indices = magnitudes.round_().to(torch.int64)
        wavenumbers = torch.arange(count, dtype=mesh.dtype, device=mesh.device)
        modes = mesh.parseval_weights.to(torch.int64)
        object.__setattr__(self, "width", width)
        object.__setattr__(self, "indices", indices)
        object.__setattr__(self, "wavenumbers", wavenumbers.mul_(width))
        object.__setattr__(
            self, "counts", mesh.decomposition.binned_sum(modes, indices, count)
        )


def shell_wavenumbers(shells: Shells) -> torch.Tensor:
    r"""Return the shell centres $\kappa_m$."""
    return shells.wavenumbers


def shell_counts(shells: Shells) -> torch.Tensor:
    """Return the number of modes in each shell, over the full set of wavenumbers."""
    return shells.counts


def flux(shells: Shells, spectrum: torch.Tensor) -> torch.Tensor:
    r"""Return the flux $\Pi(\kappa_m) = -\sum_{m' \le m} B(\kappa_{m'})\,\Delta\kappa$.

    $B$ is a budget spectrum. The value of shell $m$ belongs to its upper edge
    $(m + \tfrac12) \, \Delta\kappa$, and is positive outward.
    """
    return spectrum.cumsum(dim=-1).mul_(-shells.width)


def shell_integral(shells: Shells, spectrum: torch.Tensor) -> torch.Tensor:
    r"""Return the shell integral $\sum_m B(\kappa_m) \, \Delta\kappa$ of a spectrum.

    It is the mean the spectrum splits.
    """
    return spectrum.sum(dim=-1).mul_(shells.width)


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
            self.shells.indices,
            len(self.shells.wavenumbers),
        )
        return totals.div_(self.shells.width)


@dataclass(frozen=True)
class ShellIntegral(Operation):
    r"""The shell integral $\sum_m B(\kappa_m) \, \Delta\kappa$ of a spectrum.

    It is the mean the spectrum splits.
    """

    spectrum: Expression
    shells: Shells

    @override
    def compute(self, mesh: Mesh, spectrum: torch.Tensor) -> torch.Tensor:
        return spectrum.sum(dim=-1).mul_(self.shells.width)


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
        return spectrum.cumsum(dim=-1).mul_(-self.shells.width)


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
        return self.shells.wavenumbers


@dataclass(frozen=True)
class ShellCounts(Operation):
    """The number of modes in each shell, over the full set of wavenumbers."""

    shells: Shells

    @override
    def compute(self, mesh: Mesh) -> torch.Tensor:
        return self.shells.counts
