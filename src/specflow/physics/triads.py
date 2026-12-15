"""Triadic transfers of energy between bands of shells."""

import math
from dataclasses import dataclass
from typing import override

import torch

from specflow.graph.expressions import Composite, Expression, Operation, Stack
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


@dataclass(frozen=True)
class EdqnmShellToShellTransfer(Operation):
    r"""The EDQNM estimate $\Delta\kappa^2 \sum_{p \in Q} \sum_q S(\kappa_m, p, q)$."""

    spectrum: Expression
    bands: tuple[int, ...]
    viscosity: float
    damping: float = 0.31

    @override
    def compute(self, mesh: Mesh, spectrum: torch.Tensor) -> torch.Tensor:
        width = 2 * math.pi / mesh.length
        shells = spectrum.shape[-1]
        wavenumbers = torch.arange(
            shells, dtype=spectrum.dtype, device=spectrum.device
        ).mul_(width)
        squared = wavenumbers.square()
        rates = (wavenumbers**3 * spectrum).sqrt_().mul_(self.damping)
        rates.add_(self.viscosity * squared)
        indices = torch.arange(shells, device=spectrum.device)
        receivers, mediators = indices[:, None], indices[None, :]
        k, q = wavenumbers[:, None], wavenumbers[None, :]
        rows: list[torch.Tensor] = []
        for lower, upper in zip(self.bands[:-1], self.bands[1:], strict=True):
            row = torch.zeros_like(spectrum)
            for giver in range(lower, upper):
                p = wavenumbers[giver]
                inside = (
                    (receivers >= 1)
                    & (mediators >= 1)
                    & (mediators >= (receivers - giver).abs())
                    & (mediators <= receivers + giver)
                )
                x = EdqnmShellToShellTransfer._cosine(p, q, k)
                y = EdqnmShellToShellTransfer._cosine(k, q, p)
                z = EdqnmShellToShellTransfer._cosine(k, p, q)
                geometry = (x * y + z**3) / q
                relaxation = 1 / (rates[:, None] + rates[giver] + rates[None, :])
                bracket = squared * spectrum[giver] - squared[giver] * spectrum
                kernel = relaxation * geometry * spectrum[None, :] * bracket[:, None]
                row += kernel.where(inside, 0.0).sum(-1)
            rows.append(row.mul_(width**2))
        return torch.stack(rows)

    @staticmethod
    def _cosine(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        r"""Return the cosine $(a^2 + b^2 - c^2) / (2 a b)$ of the angle facing $c$."""
        return (a**2 + b**2 - c**2) / (2 * a * b)
