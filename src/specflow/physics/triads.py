"""Triadic transfers of energy between modes and between bands of shells."""

import math
from dataclasses import dataclass
from typing import override

import torch

from specflow.graph.expressions import (
    Capture,
    Composite,
    Expression,
    Operation,
    Stack,
)
from specflow.graph.requests import Coordinate, Request
from specflow.mesh import Mesh
from specflow.numerics.components import Inner, Outer, RealInner, SquaredNormVector
from specflow.numerics.dealiasing import QuadraticDealiasing
from specflow.numerics.elementwise import Conjugate, RealPart, SafeReciprocal
from specflow.numerics.geometry import ParsevalWeights
from specflow.numerics.shells import (
    WAVENUMBER,
    BandMask,
    ShellSum,
    ShellTotal,
    ShellWavenumbers,
)
from specflow.numerics.spectral import (
    BothHalves,
    ConvolutionPartner,
    Divergence,
    ModeValue,
    ZeroPlane,
)


@dataclass(frozen=True)
class BandCentres(Operation):
    r"""The centres $\tfrac12 (m_K + m_{K+1} - 1) \, \Delta\kappa$ of the bands."""

    bands: tuple[int, ...]

    @override
    def compute(self, mesh: Mesh) -> torch.Tensor:
        edges = torch.tensor(self.bands, dtype=mesh.dtype, device=mesh.device)
        return (edges[:-1] + edges[1:] - 1).mul_(math.pi / mesh.length)


@dataclass(frozen=True)
class SampledWavenumbers(Operation):
    r"""The magnitudes $|\kappa|$ of sampled integer wavenumbers."""

    wavenumbers: tuple[tuple[int, ...], ...]

    @override
    def compute(self, mesh: Mesh) -> torch.Tensor:
        integers = torch.tensor(self.wavenumbers, dtype=mesh.dtype, device=mesh.device)
        return integers.square().sum(-1).sqrt_().mul_(2 * math.pi / mesh.length)


@dataclass(frozen=True)
class PlaneWavenumbers(Operation):
    r"""The wavenumbers $\kappa_j$ along an axis of a plane, in storage order."""

    axis: int

    @override
    def compute(self, mesh: Mesh) -> torch.Tensor:
        points = mesh.points
        indices = torch.arange(points, device=mesh.device)
        last_of_2d = mesh.dimension == 2 and self.axis == 1
        beyond = points // 2 if last_of_2d else points // 2 - 1
        integers = torch.where(indices > beyond, indices - points, indices)
        return integers.to(mesh.dtype).mul_(2 * math.pi / mesh.length)


GIVING_WAVENUMBER = Coordinate("giving_wavenumber", r"$\kappa'$", ShellWavenumbers())
GIVING_PLANE = (
    Coordinate("giving_x_wavenumber", r"$\kappa'_x$", PlaneWavenumbers(0)),
    Coordinate("giving_y_wavenumber", r"$\kappa'_y$", PlaneWavenumbers(1)),
)


def _sampled(wavenumbers: tuple[tuple[int, ...], ...]) -> Coordinate:
    r"""Return the coordinate of the sampled receivers $|\kappa|$."""
    return Coordinate(
        "sampled_wavenumber", r"$|\kappa|$", SampledWavenumbers(wavenumbers)
    )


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


def shell_to_shell_transfer(
    velocity_spectral: Expression,
    bands: tuple[int, ...],
    dealiasing: type[QuadraticDealiasing],
) -> Request:
    """Return the ``ShellToShellTransfer`` with attributes ``band_edges``."""
    return Request(
        ShellToShellTransfer(velocity_spectral, bands, dealiasing),
        r"$T(\kappa|Q)$",
        (Coordinate("giving_band", r"$\kappa^Q$", BandCentres(bands)), WAVENUMBER),
        {"band_edges": Capture("band_edges", torch.tensor(bands))},
    )


def _transfer_halves(
    velocity_spectral: Expression, wavenumber: tuple[int, ...]
) -> tuple[Expression, Expression]:
    r"""Return $T(\kappa|\kappa')$ and $T(\kappa|-\kappa')$ at each stored $\kappa'$."""
    mirror = tuple(-n for n in wavenumber)
    value = ModeValue(velocity_spectral, wavenumber)
    direct = Inner(Conjugate(value), velocity_spectral) * Divergence(
        ConvolutionPartner(velocity_spectral, wavenumber)
    )
    mirrored = Inner(value, velocity_spectral) * Divergence(
        ConvolutionPartner(velocity_spectral, mirror)
    )
    return -RealPart(direct), -RealPart(mirrored)


@dataclass(frozen=True)
class ModeToModeTransfer(Composite):
    r"""The transfer $T(\kappa|\kappa')$ on the plane $\kappa'_3 = 0$, or 2D."""

    velocity_spectral: Expression
    wavenumbers: tuple[tuple[int, ...], ...]

    @override
    def expand(self, mesh: Mesh) -> Expression:
        rows: list[Expression] = []
        for wavenumber in self.wavenumbers:
            direct, mirrored = _transfer_halves(self.velocity_spectral, wavenumber)
            if mesh.dimension == 3:
                rows.append(ZeroPlane(direct))
            else:
                rows.append(BothHalves(direct, mirrored))
        return Stack(tuple(rows), axes_after=2)


def mode_to_mode_transfer(
    velocity_spectral: Expression, wavenumbers: tuple[tuple[int, ...], ...]
) -> Request:
    """Return the ``ModeToModeTransfer`` with attributes ``sampled_wavenumbers``."""
    return Request(
        ModeToModeTransfer(velocity_spectral, wavenumbers),
        r"$T(\kappa|\kappa')$",
        (_sampled(wavenumbers), *GIVING_PLANE),
        {
            "sampled_wavenumbers": Capture(
                "sampled_wavenumbers", torch.tensor(wavenumbers)
            )
        },
    )


@dataclass(frozen=True)
class ModeToShellTransfer(Composite):
    r"""The transfer $T(\kappa|m)$, the sum of $T(\kappa|\kappa')$ over shell $m$."""

    velocity_spectral: Expression
    wavenumbers: tuple[tuple[int, ...], ...]

    @override
    def expand(self, mesh: Mesh) -> Expression:
        rows: list[Expression] = []
        for wavenumber in self.wavenumbers:
            direct, mirrored = _transfer_halves(self.velocity_spectral, wavenumber)
            beyond_plane = ParsevalWeights() - 1.0
            rows.append(ShellTotal(direct + mirrored * beyond_plane))
        return Stack(tuple(rows), axes_after=1)


def mode_to_shell_transfer(
    velocity_spectral: Expression, wavenumbers: tuple[tuple[int, ...], ...]
) -> Request:
    """Return the ``ModeToShellTransfer`` with attributes ``sampled_wavenumbers``."""
    return Request(
        ModeToShellTransfer(velocity_spectral, wavenumbers),
        r"$T(\kappa|m)$",
        (_sampled(wavenumbers), GIVING_WAVENUMBER),
        {
            "sampled_wavenumbers": Capture(
                "sampled_wavenumbers", torch.tensor(wavenumbers)
            )
        },
    )


def _potential_halves(
    velocity_spectral: Expression, wavenumber: tuple[int, ...], width: float
) -> tuple[Expression, Expression]:
    r"""Return $\Phi(\kappa|\kappa')$ and $\Phi(\kappa|-\kappa')$."""
    energy_spectral = 0.5 * SquaredNormVector(velocity_spectral)
    mirror = tuple(-n for n in wavenumber)
    prefactor = 2**1.5 * width * math.sqrt(sum(n * n for n in wavenumber))
    value = ModeValue(energy_spectral, wavenumber)
    direct = value * energy_spectral * ConvolutionPartner(energy_spectral, wavenumber)
    mirrored = value * energy_spectral * ConvolutionPartner(energy_spectral, mirror)
    return prefactor * direct**0.5, prefactor * mirrored**0.5


@dataclass(frozen=True)
class ModeToModePotential(Composite):
    r"""The potential $\Phi(\kappa|\kappa')$ on the plane $\kappa'_3 = 0$, or 2D."""

    velocity_spectral: Expression
    wavenumbers: tuple[tuple[int, ...], ...]

    @override
    def expand(self, mesh: Mesh) -> Expression:
        width = 2 * math.pi / mesh.length
        rows: list[Expression] = []
        for wavenumber in self.wavenumbers:
            direct, mirrored = _potential_halves(
                self.velocity_spectral, wavenumber, width
            )
            if mesh.dimension == 3:
                rows.append(ZeroPlane(direct))
            else:
                rows.append(BothHalves(direct, mirrored))
        return Stack(tuple(rows), axes_after=2)


def mode_to_mode_potential(
    velocity_spectral: Expression, wavenumbers: tuple[tuple[int, ...], ...]
) -> Request:
    """Return the ``ModeToModePotential`` with attributes ``sampled_wavenumbers``."""
    return Request(
        ModeToModePotential(velocity_spectral, wavenumbers),
        r"$\Phi(\kappa|\kappa')$",
        (_sampled(wavenumbers), *GIVING_PLANE),
        {
            "sampled_wavenumbers": Capture(
                "sampled_wavenumbers", torch.tensor(wavenumbers)
            )
        },
    )


@dataclass(frozen=True)
class ModeToShellPotential(Composite):
    r"""The potential $\Phi(\kappa|m)$, summed over shell $m$."""

    velocity_spectral: Expression
    wavenumbers: tuple[tuple[int, ...], ...]

    @override
    def expand(self, mesh: Mesh) -> Expression:
        width = 2 * math.pi / mesh.length
        rows: list[Expression] = []
        for wavenumber in self.wavenumbers:
            direct, mirrored = _potential_halves(
                self.velocity_spectral, wavenumber, width
            )
            beyond_plane = ParsevalWeights() - 1.0
            rows.append(ShellTotal(direct + mirrored * beyond_plane))
        return Stack(tuple(rows), axes_after=1)


def mode_to_shell_potential(
    velocity_spectral: Expression, wavenumbers: tuple[tuple[int, ...], ...]
) -> Request:
    """Return the ``ModeToShellPotential`` with attributes ``sampled_wavenumbers``."""
    return Request(
        ModeToShellPotential(velocity_spectral, wavenumbers),
        r"$\Phi(\kappa|m)$",
        (_sampled(wavenumbers), GIVING_WAVENUMBER),
        {
            "sampled_wavenumbers": Capture(
                "sampled_wavenumbers", torch.tensor(wavenumbers)
            )
        },
    )


@dataclass(frozen=True)
class Efficiency(Composite):
    r"""The ratio $\overline{T} / \overline{\Phi}$, zero where $\overline{\Phi} = 0$."""

    transfer: Expression
    potential: Expression

    @override
    def expand(self, mesh: Mesh) -> Expression:
        return self.transfer * SafeReciprocal(self.potential)


def _rates(
    wavenumbers: torch.Tensor, spectrum: torch.Tensor, viscosity: float, damping: float
) -> torch.Tensor:
    r"""Return the damping rates $\eta = \nu \kappa^2 + \lambda [\kappa^3 E]^{1/2}$."""
    rates = (wavenumbers**3 * spectrum).sqrt_().mul_(damping)
    return rates.add_(viscosity * wavenumbers.square())


def _cosine(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    r"""Return the cosine $(a^2 + b^2 - c^2) / (2 a b)$ of the angle facing $c$."""
    return (a**2 + b**2 - c**2) / (2 * a * b)


def _kernel(
    sides: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    spectra: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    rates: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    cosines: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
) -> torch.Tensor:
    r"""Return $S = \theta_{kpq} \frac{xy + z^3}{q} E(q) [k^2 E(p) - p^2 E(k)]$."""
    k, p, q = sides
    energy_k, energy_p, energy_q = spectra
    x, y, z = cosines
    relaxation = 1 / (rates[0] + rates[1] + rates[2])
    bracket = k**2 * energy_p - p**2 * energy_k
    return relaxation * ((x * y + z**3) / q) * energy_q * bracket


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
        rates = _rates(wavenumbers, spectrum, self.viscosity, self.damping)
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
                kernel = _kernel(
                    (k, p, q),
                    (spectrum[:, None], spectrum[giver], spectrum[None, :]),
                    (rates[:, None], rates[giver], rates[None, :]),
                    (_cosine(p, q, k), _cosine(k, q, p), _cosine(k, p, q)),
                )
                row += kernel.where(inside, 0.0).sum(-1)
            rows.append(row.mul_(width**2))
        return torch.stack(rows)


@dataclass(frozen=True)
class EdqnmModeToModeTransfer(Operation):
    r"""The EDQNM $H(\kappa|\kappa')$ on the plane $\kappa'_3 = 0$, per $\kappa$."""

    spectrum: Expression
    wavenumbers: tuple[tuple[int, int, int], ...]
    viscosity: float
    damping: float = 0.31

    @override
    def compute(self, mesh: Mesh, spectrum: torch.Tensor) -> torch.Tensor:
        width = 2 * math.pi / mesh.length
        shells = spectrum.shape[-1]
        centres = torch.arange(
            shells, dtype=spectrum.dtype, device=spectrum.device
        ).mul_(width)
        rates = _rates(centres, spectrum, self.viscosity, self.damping)
        line = torch.arange(mesh.points, device=spectrum.device)
        line = (line + mesh.points // 2) % mesh.points - mesh.points // 2
        first, second = torch.meshgrid(line, line, indexing="ij")
        partners = torch.stack([first, second, torch.zeros_like(first)])
        sampled = torch.tensor(self.wavenumbers, device=spectrum.device)
        sampled = sampled[:, :, None, None]
        norms = tuple(
            vector.square().sum(-3).to(spectrum.dtype).sqrt_()
            for vector in (sampled, partners, sampled - partners)
        )
        indices = tuple(norm.round().to(torch.int64) for norm in norms)
        inside = torch.ones_like(norms[2], dtype=torch.bool)
        for index in indices:
            inside = inside & (index >= 1) & (index < shells)
        indices = tuple(index.clamp(max=shells - 1) for index in indices)
        k, p, q = (centres[index] for index in indices)
        exact_k, exact_p, exact_q = norms
        kernel = _kernel(
            (k, p, q),
            (spectrum[indices[0]], spectrum[indices[1]], spectrum[indices[2]]),
            (rates[indices[0]], rates[indices[1]], rates[indices[2]]),
            (
                _cosine(exact_p, exact_q, exact_k),
                _cosine(exact_k, exact_q, exact_p),
                _cosine(exact_k, exact_p, exact_q),
            ),
        )
        rate = kernel * width**6 / (8 * math.pi**2 * k * p * q)
        return rate.where(inside, 0.0)
