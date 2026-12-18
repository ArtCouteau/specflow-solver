"""Shells of integer wavenumbers, and the flux and shell integral of a spectrum."""

import math
from dataclasses import dataclass
from typing import override

import torch

from specflow.graph.expressions import (
    ComponentwiseOperation,
    Expression,
    Operation,
)
from specflow.graph.requests import Coordinate
from specflow.mesh import Mesh


def _width(mesh: Mesh) -> float:
    r"""Return the shell width $\Delta\kappa$."""
    return 2 * math.pi / mesh.length


def _indices(mesh: Mesh) -> torch.Tensor:
    r"""Return the shell $\mathrm{round}(|n|)$ of each mode.

    $|n|^2$ is an exact integer, and so is its float while $d (N/2)^2 < 2^{24}$,
    that is $N \le 4728$ in 3D in float32; $|n|$ is never a half-integer, so the
    round-off of the square root cannot move a mode to another shell.
    """
    squared = mesh.integer_wavenumbers_squared.to(mesh.dtype)
    return squared.sqrt_().round_().to(torch.int64)


def _centres(mesh: Mesh) -> torch.Tensor:
    r"""Return the shell centres $\kappa_m = m \, \Delta\kappa$."""
    count = round(math.sqrt(mesh.dimension) * mesh.points / 2) + 1
    centres = torch.arange(count, dtype=mesh.dtype, device=mesh.device)
    return centres.mul_(_width(mesh))


@dataclass(frozen=True)
class ShellSum(ComponentwiseOperation):
    r"""The spectrum $\frac{1}{\Delta\kappa} \sum_{\mathrm{round}(|n|) = m} f(n)$."""

    field_spectral: Expression

    @override
    def compute(self, mesh: Mesh, field_spectral: torch.Tensor) -> torch.Tensor:
        totals = mesh.decomposition.binned_sum(
            field_spectral * mesh.parseval_weights,
            _indices(mesh),
            len(_centres(mesh)),
        )
        return totals.div_(_width(mesh))

    @override
    def axes_after(self, mesh: Mesh, operands: tuple[int, ...]) -> int:
        return 1


@dataclass(frozen=True)
class ShellTotal(ComponentwiseOperation):
    r"""The sum $\sum_{\mathrm{round}(|n|) = m} f(n)$ over the local modes."""

    field_spectral: Expression

    @override
    def compute(self, mesh: Mesh, field_spectral: torch.Tensor) -> torch.Tensor:
        return mesh.decomposition.binned_sum(
            field_spectral, _indices(mesh), len(_centres(mesh))
        )

    @override
    def axes_after(self, mesh: Mesh, operands: tuple[int, ...]) -> int:
        return 1


@dataclass(frozen=True)
class ShellIntegral(Operation):
    r"""The shell integral $\sum_m B(\kappa_m) \, \Delta\kappa$ of a spectrum."""

    spectrum: Expression

    @override
    def compute(self, mesh: Mesh, spectrum: torch.Tensor) -> torch.Tensor:
        return spectrum.sum(dim=-1).mul_(_width(mesh))


@dataclass(frozen=True)
class SpectralFlux(Operation):
    r"""The flux $\Pi(\kappa_m) = -\sum_{m' \le m} B(\kappa_{m'})\,\Delta\kappa$."""

    spectrum: Expression

    @override
    def compute(self, mesh: Mesh, spectrum: torch.Tensor) -> torch.Tensor:
        return spectrum.cumsum(dim=-1).mul_(-_width(mesh))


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

    @override
    def compute(self, mesh: Mesh) -> torch.Tensor:
        return _centres(mesh)


WAVENUMBER = Coordinate("wavenumber", r"$\kappa$", ShellWavenumbers())


@dataclass(frozen=True)
class ShellCounts(Operation):
    """The number of modes in each shell, over the full set of wavenumbers."""

    @override
    def compute(self, mesh: Mesh) -> torch.Tensor:
        return ShellCounts._counts(mesh)

    @staticmethod
    def _counts(mesh: Mesh) -> torch.Tensor:
        """Return the number of modes in each shell, over all the wavenumbers."""
        modes = mesh.parseval_weights.to(torch.int64)
        return mesh.decomposition.binned_sum(modes, _indices(mesh), len(_centres(mesh)))


@dataclass(frozen=True)
class ShellBroadcast(Operation):
    r"""The spectrum broadcast to its modes: $B(\kappa_m)$ at each mode of shell $m$."""

    spectrum: Expression

    @override
    def compute(self, mesh: Mesh, spectrum: torch.Tensor) -> torch.Tensor:
        return spectrum[..., _indices(mesh)]


@dataclass(frozen=True)
class BandMask(Operation):
    r"""The mask of the modes in the shells $\mathrm{lower} \le m < \mathrm{upper}$."""

    lower: int
    upper: int

    @override
    def compute(self, mesh: Mesh) -> torch.Tensor:
        indices = _indices(mesh)
        return ((indices >= self.lower) & (indices < self.upper)).to(mesh.dtype)


def logarithmic_bands(ratio: float, mesh: Mesh) -> tuple[int, ...]:
    r"""Return the distinct $\mathrm{round}(r^k)$ below the shell count, then it."""
    if ratio <= 1:
        raise ValueError(f"ratio must be greater than 1, got {ratio}")
    count = len(_centres(mesh))
    edges: list[int] = []
    power = 0
    while (edge := round(ratio**power)) < count:
        if edge not in edges:
            edges.append(edge)
        power += 1
    return (*edges, count)
