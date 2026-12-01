"""The two kinds of terms of an equation, and the terms built on them.

A linear term is diagonal in spectral space: its contribution is its multiplier
times the equation's variable, and the multiplier enters the linear operator.
A nonlinear term computes its contribution from the state and the time. Both declare
``reads``, the state keys they read with the component shape expected for each,
``()`` for a scalar and ``(d,)`` for a vector. A stateful term is a nonlinear term
with a term state, frozen over the stages of a step and advanced once after it.
"""

import math
from abc import ABC, abstractmethod
from collections.abc import Mapping
from typing import override

import torch

from specflow import algebra
from specflow.dealiasing import TwoThirdsDealiasing
from specflow.mesh import Mesh

type State = Mapping[str, torch.Tensor]


class LinearTerm(ABC):
    """A term fully described by one constant multiplier per wavenumber."""

    @property
    @abstractmethod
    def name(self) -> str:
        """The key of the term's contribution."""

    @property
    @abstractmethod
    def reads(self) -> Mapping[str, tuple[int, ...]]:
        """The component shape of each state key the term reads."""

    @property
    @abstractmethod
    def multiplier(self) -> torch.Tensor:
        """The multiplier of each wavenumber, broadcast over the components."""


class NonlinearTerm(ABC):
    """A term evaluated from the state and the time."""

    @property
    @abstractmethod
    def name(self) -> str:
        """The key of the term's contribution."""

    @property
    @abstractmethod
    def reads(self) -> Mapping[str, tuple[int, ...]]:
        """The component shape of each state key the term reads."""

    @abstractmethod
    def contribution(self, state: State, time: float) -> torch.Tensor:
        """Return the term's contribution in spectral space, before any projection."""


class StatefulTerm(NonlinearTerm):
    """A nonlinear term with a term state, which the simulation alone advances.

    The simulation calls ``reset`` at the start of a run, ``load`` at the start of
    a resumed run and ``advance`` after every step, before any diagnostic.
    """

    @property
    @abstractmethod
    def term_state(self) -> Mapping[str, torch.Tensor]:
        """The tensors of the term state, by key."""

    @abstractmethod
    def load(self, term_state: Mapping[str, torch.Tensor]) -> None:
        """Set the term state from CPU tensors by key, copying them."""

    @abstractmethod
    def reset(self) -> None:
        """Set the term state to its initial value."""

    @abstractmethod
    def advance(self, time_step: float) -> None:
        """Advance the term state over a step of ``time_step``."""


type Term = LinearTerm | NonlinearTerm


class Diffusion(LinearTerm):
    r"""The linear term $\alpha \nabla^2 q$ of a variable, with a constant $\alpha$."""

    def __init__(
        self,
        mesh: Mesh,
        variable: str,
        diffusivity: float,
        components: tuple[int, ...] = (),
    ) -> None:
        self._variable = variable
        self._components = components
        self._multiplier = mesh.wavenumbers_squared * -diffusivity

    @property
    @override
    def name(self) -> str:
        return "diffusion"

    @property
    @override
    def reads(self) -> Mapping[str, tuple[int, ...]]:
        return {self._variable: self._components}

    @property
    @override
    def multiplier(self) -> torch.Tensor:
        return self._multiplier


class Advection(NonlinearTerm):
    r"""The nonlinear term of transport by the velocity, in divergence form.

    The velocity advects itself, $-\partial_j (u_i u_j)$, and any other variable is a
    scalar, $-\partial_j (u_j \theta)$. The product is dealiased; the term is not
    projected.
    """

    def __init__(
        self,
        mesh: Mesh,
        dealiasing: TwoThirdsDealiasing,
        variable: str,
        velocity: str = "velocity",
    ) -> None:
        self._mesh = mesh
        self._dealiasing = dealiasing
        self._variable = variable
        self._velocity = velocity

    @property
    @override
    def name(self) -> str:
        return "advection"

    @property
    @override
    def reads(self) -> Mapping[str, tuple[int, ...]]:
        return {self._velocity: (self._mesh.dimension,), self._variable: self._shape}

    @property
    def _shape(self) -> tuple[int, ...]:
        if self._variable == self._velocity:
            return (self._mesh.dimension,)
        return ()

    @override
    def contribution(self, state: State, time: float) -> torch.Tensor:
        velocity_spectral = state[self._velocity]
        if self._variable == self._velocity:
            flux_spectral = self._dealiasing.product(
                self._velocity_flux, velocity_spectral
            )
        else:
            flux_spectral = self._dealiasing.product(
                self._scalar_flux, state[self._variable], velocity_spectral
            )
        return self._mesh.divergence(flux_spectral).neg_()

    def _velocity_flux(self, velocity_physical: torch.Tensor) -> torch.Tensor:
        return algebra.outer(velocity_physical, velocity_physical, self._mesh.dimension)

    def _scalar_flux(
        self, scalar_physical: torch.Tensor, velocity_physical: torch.Tensor
    ) -> torch.Tensor:
        component_axis = -self._mesh.dimension - 1
        return scalar_physical.unsqueeze(component_axis) * velocity_physical


class OrnsteinUhlenbeckForcing(StatefulTerm):
    r"""An Ornstein-Uhlenbeck forcing of the modes with $0 < |\kappa| \le \kappa_f$.

    The coefficients $a$ of the forced modes start from a draw of the steady
    distribution and evolve at each ``advance`` by the exact update
    $a \leftarrow a e^{-\Delta t / \tau} + \sigma \sqrt{1 - e^{-2 \Delta t / \tau}}
    \, \xi$, with $\xi$ unit Gaussian noise drawn solenoidal and Hermitian, so that the
    force is real and the projection removes none of it. The variance is shared
    equally by the forced modes and the directions normal to each wavenumber, so that
    the steady mean of $\langle f_i f_i \rangle$ is the amplitude squared. The
    coefficients and the generator live on the CPU, in the mesh's dtype, so that one
    seed gives one forcing on every device and rank: the term state is
    ``coefficients``, the real and imaginary parts of each component of each forced
    mode on a last axis, and ``generator``, the generator's state. The contribution
    is placed in the local spectral block once per ``advance`` and reused over the
    stages of a step; it reads no state key. ``reset``, ``load`` and ``advance``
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
