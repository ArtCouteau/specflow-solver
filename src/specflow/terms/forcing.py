"""Forcing of the velocity by an Ornstein-Uhlenbeck process."""

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import override

import torch

from specflow.graph.expressions import Expression, Input, Operation
from specflow.mesh import Mesh, integer_wavenumbers
from specflow.physics.stochastic import OrnsteinUhlenbeckProcess
from specflow.terms.base import NonlinearTerm


class ForcingOrnsteinUhlenbeck(NonlinearTerm):
    r"""An Ornstein-Uhlenbeck forcing of the modes with $0 < |\kappa| \le \kappa_f$.

    The forcing builds its own Ornstein-Uhlenbeck process, ``stochastic_process``,
    with the real and imaginary parts of each component of each forced mode as values,
    and its forced modes shape them into a solenoidal force, Hermitian on the plane
    $\kappa_z = 0$, wherever its contribution is evaluated. The contribution reads the
    values as the input named after the stochastic process and no state key.

    Args:
        mesh: A 2D or 3D mesh.
        correlation_time: The correlation time $\tau$, positive and finite.
        amplitude: The rms of the steady force, non-negative and finite.
        largest_wavenumber: The dimensional $\kappa_f$, met within a relative
            $10^{-10}$; it must force at least one mode and no Nyquist mode.
        seed: The seed of the stochastic process's generator.
        name: The name of the stochastic process.
    """

    def __init__(
        self,
        mesh: Mesh,
        correlation_time: float,
        amplitude: float,
        largest_wavenumber: float,
        seed: int,
        *,
        name: str = "forcing",
    ) -> None:
        self._forced_modes = ForcedModes(mesh, largest_wavenumber)
        if not (math.isfinite(amplitude) and amplitude >= 0):
            raise ValueError(
                f"amplitude must be non-negative and finite, got {amplitude}"
            )
        modes = self._forced_modes.modes
        deviation = amplitude / math.sqrt(2 * modes * (mesh.dimension - 1))
        self.stochastic_process = OrnsteinUhlenbeckProcess(
            name,
            self._forced_modes.numel,
            mesh.dtype,
            seed,
            correlation_time,
            deviation,
        )

    @override
    def contribution(
        self, state: Mapping[str, Expression], time: Expression
    ) -> Expression:
        values = Input(self.stochastic_process.name)
        return ShapedForcing(values, self._forced_modes)


class ForcedModes:
    r"""The modes with $0 < |\kappa| \le \kappa_f$, which shape values into a force.

    ``modes`` counts the forced modes over the full set of wavenumbers, complex
    conjugates included, and ``numel`` the real values shaped: the real and imaginary
    parts of each component of each forced mode with $\kappa_z \ge 0$. Two forced modes
    are equal only when they are the same object.

    Args:
        mesh: A 2D or 3D mesh.
        largest_wavenumber: The dimensional $\kappa_f$, met within a relative
            $10^{-10}$; it must force at least one mode and no Nyquist mode.
    """

    def __init__(self, mesh: Mesh, largest_wavenumber: float) -> None:
        if mesh.dimension == 1:
            raise ValueError("forcing needs a 2D or 3D mesh, got 1D")
        integers = integer_wavenumbers(mesh.points, mesh.dimension)
        forced = _forced(mesh, integers, largest_wavenumber)
        positions = torch.full(forced.shape, -1, dtype=torch.int64)
        positions[forced] = torch.arange(int(forced.sum().item()))
        indices = forced.nonzero()
        vectors = integers[:, forced].to(mesh.dtype)
        self._directions = vectors.div_(vectors.square().sum(dim=0).sqrt_())
        on_plane = indices[:, -1] == 0
        self._plane = on_plane.nonzero().squeeze(1)
        partners = (mesh.points - indices[on_plane]).remainder_(mesh.points)
        partners[:, -1] = 0
        self._partners = positions[tuple(partners.unbind(dim=1))]
        self.modes = 2 * len(indices) - len(self._plane)
        self.numel = 2 * self._directions.numel()
        self._local_modes, self._local_indices = _local(mesh, indices)
        self._mesh = mesh

    def force_spectral(self, values: torch.Tensor) -> torch.Tensor:
        """Return the force on the mesh of the modes, shaped from ``numel`` values."""
        mesh = self._mesh
        coefficients = self._shaped(values)[:, self._local_modes]
        force_spectral = torch.zeros(
            (mesh.dimension, *mesh.spectral_shape),
            dtype=mesh.complex_dtype,
            device=mesh.device,
        )
        index = (slice(None), *self._local_indices)
        force_spectral[index] = coefficients.to(mesh.device)
        return force_spectral

    def _shaped(self, values: torch.Tensor) -> torch.Tensor:
        directions = self._directions
        pairs = values.view(*directions.shape, 2)
        coefficients = torch.view_as_complex(pairs).clone()
        along = (directions * coefficients).sum(dim=0)
        coefficients.sub_(directions * along)
        symmetric = coefficients[:, self._partners].conj_physical_()
        symmetric.add_(coefficients[:, self._plane]).mul_(math.sqrt(0.5))
        coefficients[:, self._plane] = symmetric
        return coefficients


@dataclass(frozen=True)
class ShapedForcing(Operation):
    """The force of an Ornstein-Uhlenbeck forcing, shaped from its process's values.

    The force lies on the mesh the forced modes were built on.
    """

    values: Expression
    forced_modes: ForcedModes

    @override
    def compute(self, mesh: Mesh, values: torch.Tensor) -> torch.Tensor:
        return self.forced_modes.force_spectral(values)


def _forced(
    mesh: Mesh, integers: torch.Tensor, largest_wavenumber: float
) -> torch.Tensor:
    magnitudes = integers.square().sum(dim=0).to(torch.float64).sqrt_()
    limit = largest_wavenumber * (1 + 1e-10) * mesh.length / (2 * math.pi)
    forced = (magnitudes > 0).logical_and_(magnitudes <= limit)
    if not bool(forced.any().item()):
        raise ValueError(f"largest wavenumber {largest_wavenumber} forces no mode")
    nyquist = (integers.abs() == mesh.points // 2).any(dim=0)
    if bool(forced.logical_and(nyquist).any().item()):
        raise ValueError(
            f"largest wavenumber {largest_wavenumber} reaches the Nyquist modes"
        )
    return forced


def _local(
    mesh: Mesh, indices: torch.Tensor
) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
    slices = mesh.decomposition.spectral_slices
    inside = torch.ones(len(indices), dtype=torch.bool)
    for axis, block in enumerate(slices):
        column = indices[:, axis]
        inside.logical_and_(column >= block.start).logical_and_(column < block.stop)
    local_modes = inside.nonzero().squeeze(1)
    local_indices = tuple(
        indices[local_modes, axis].sub(block.start).to(mesh.device)
        for axis, block in enumerate(slices)
    )
    return local_modes, local_indices
