"""Forcing of the velocity by an Ornstein-Uhlenbeck process."""

import math
from collections.abc import Mapping
from typing import override

import torch

from specflow.mesh import Mesh
from specflow.terms.base import State, StatefulTerm


class OrnsteinUhlenbeckForcing(StatefulTerm):
    r"""An Ornstein-Uhlenbeck forcing of the modes with $0 < |\kappa| \le \kappa_f$.

    The term state is ``coefficients``, the real and imaginary parts of each component
    of each forced mode on a last axis, and ``generator``, the state of the CPU
    generator. The term reads no state key. ``reset``, ``load`` and ``advance``
    overwrite the contribution and the coefficients in place.

    Args:
        mesh: A 2D or 3D mesh.
        correlation_time: The correlation time $\tau$, positive and finite.
        amplitude: The rms of the steady force, non-negative and finite.
        largest_wavenumber: The dimensional $\kappa_f$, met within a relative
            $10^{-10}$; it must force at least one mode and no Nyquist mode.
        seed: The seed of the generator, restored by ``reset``.
    """

    def __init__(
        self,
        mesh: Mesh,
        correlation_time: float,
        amplitude: float,
        largest_wavenumber: float,
        seed: int,
    ) -> None:
        if mesh.dimension == 1:
            raise ValueError("forcing needs a 2D or 3D mesh, got 1D")
        if not (math.isfinite(correlation_time) and correlation_time > 0):
            raise ValueError(
                f"correlation time must be positive and finite, got {correlation_time}"
            )
        if not (math.isfinite(amplitude) and amplitude >= 0):
            raise ValueError(
                f"amplitude must be non-negative and finite, got {amplitude}"
            )
        self._mesh = mesh
        self._correlation_time = correlation_time
        self._seed = seed
        integers = _global_integers(mesh)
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
        modes = 2 * len(indices) - len(self._plane)
        self._deviation = amplitude / math.sqrt(modes * (mesh.dimension - 1))
        self._local_modes, self._local_indices = _local(mesh, indices)
        self._coefficients = torch.empty((*self._directions.shape, 2), dtype=mesh.dtype)
        self._contribution_spectral = torch.zeros(
            (mesh.dimension, *mesh.spectral_shape),
            dtype=mesh.complex_dtype,
            device=mesh.device,
        )
        self._generator = torch.Generator()
        self.reset()

    @property
    @override
    def name(self) -> str:
        return "forcing"

    @property
    @override
    def reads(self) -> Mapping[str, tuple[int, ...]]:
        return {}

    @property
    @override
    def term_state(self) -> Mapping[str, torch.Tensor]:
        return {
            "coefficients": self._coefficients,
            "generator": self._generator.get_state(),
        }

    @override
    def load(self, term_state: Mapping[str, torch.Tensor]) -> None:
        expected = {"coefficients", "generator"}
        for key in sorted(expected - term_state.keys()):
            raise ValueError(f"forcing term state is missing the key {key!r}")
        for key in sorted(term_state.keys() - expected):
            raise ValueError(f"forcing term state holds the unexpected key {key!r}")
        coefficients = term_state["coefficients"]
        if coefficients.shape != self._coefficients.shape:
            raise ValueError(
                f"coefficients have shape {tuple(coefficients.shape)}, expected "
                f"{tuple(self._coefficients.shape)}"
            )
        generator = term_state["generator"]
        if generator.dtype != torch.uint8:
            raise ValueError(
                f"generator state has dtype {generator.dtype}, expected torch.uint8"
            )
        self._generator.set_state(generator.clone())
        self._coefficients.copy_(coefficients)
        self._place()

    @override
    def reset(self) -> None:
        self._generator.manual_seed(self._seed)
        self._coefficients.copy_(self._noise()).mul_(self._deviation)
        self._place()

    @override
    def advance(self, time_step: float) -> None:
        ratio = time_step / self._correlation_time
        gain = self._deviation * math.sqrt(-math.expm1(-2 * ratio))
        noise = self._noise().mul_(gain)
        self._coefficients.mul_(math.exp(-ratio)).add_(noise)
        self._place()

    @override
    def contribution(self, state: State, time: float) -> torch.Tensor:
        return self._contribution_spectral

    def _noise(self) -> torch.Tensor:
        directions = self._directions
        noise = torch.randn(
            (*directions.shape, 2), generator=self._generator, dtype=directions.dtype
        ).mul_(math.sqrt(0.5))
        noise_complex = torch.view_as_complex(noise)
        along = (directions * noise_complex).sum(dim=0)
        noise_complex.sub_(directions * along)
        symmetric = noise_complex[:, self._partners].conj_physical_()
        symmetric.add_(noise_complex[:, self._plane]).mul_(math.sqrt(0.5))
        noise_complex[:, self._plane] = symmetric
        return noise

    def _place(self) -> None:
        local = torch.view_as_complex(self._coefficients)[:, self._local_modes]
        contribution_spectral = self._contribution_spectral.zero_()
        index = (slice(None), *self._local_indices)
        contribution_spectral[index] = local.to(self._mesh.device)


def _global_integers(mesh: Mesh) -> torch.Tensor:
    points = mesh.points
    full = (torch.arange(points) + points // 2).remainder_(points).sub_(points // 2)
    last = torch.arange(points // 2 + 1)
    axes = (mesh.dimension - 1) * [full] + [last]
    return torch.stack(torch.meshgrid(*axes, indexing="ij"))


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
