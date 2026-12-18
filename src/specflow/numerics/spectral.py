"""Spectral operations: transforms, derivatives, projection, masks and planes."""

import math
from dataclasses import dataclass
from typing import override

import torch

from specflow.graph.expressions import (
    Capture,
    Component,
    ComponentwiseOperation,
    Composite,
    Constant,
    Derivative,
    Expression,
    Operation,
    Power,
    Scale,
    StructuralOperation,
    total,
)
from specflow.graph.requests import Coordinate, Request, component_coordinate
from specflow.mesh import Mesh
from specflow.numerics.components import (
    Cross2D,
    Cross3D,
    SquaredNormVector,
)
from specflow.numerics.elementwise import Exp, SafeReciprocal
from specflow.numerics.geometry import (
    AxisPositions,
    IntegerWavenumbers,
    Wavenumbers,
    WavenumbersSquared,
)


@dataclass(frozen=True)
class ToPhysical(ComponentwiseOperation):
    """A spectral field at the mesh points."""

    field_spectral: Expression

    @override
    def compute(self, mesh: Mesh, field_spectral: torch.Tensor) -> torch.Tensor:
        return mesh.decomposition.to_physical(field_spectral)


@dataclass(frozen=True)
class ToSpectral(ComponentwiseOperation):
    """The Fourier coefficients of a field at the mesh points.

    They are zero on the Nyquist modes, as in every spectral field (ADR-0011).
    """

    field_physical: Expression

    @override
    def compute(self, mesh: Mesh, field_physical: torch.Tensor) -> torch.Tensor:
        field_spectral = mesh.decomposition.to_spectral(field_physical)
        return field_spectral.mul_(mesh.nyquist_mask)


@dataclass(frozen=True)
class Gradient(StructuralOperation):
    r"""The gradient $\partial_j f_i$ of a spectral field, $j$ the last component."""

    field_spectral: Expression

    @override
    def component(self, index: tuple[int, ...], mesh: Mesh) -> Expression:
        operand = Component(self.field_spectral, index[:-1])
        return Derivative(operand, axis=index[-1])

    @override
    def compute(self, mesh: Mesh, field_spectral: torch.Tensor) -> torch.Tensor:
        derivative_axis = -mesh.dimension - 1
        gradient_spectral = field_spectral.unsqueeze(derivative_axis) * mesh.wavenumbers
        return gradient_spectral.mul_(1j)

    @override
    def axes(self, operands: tuple[int, ...]) -> int:
        return operands[0] + 1


@dataclass(frozen=True)
class Divergence(Composite):
    """The divergence of a spectral field, contracting its last component axis."""

    field_spectral: Expression

    @override
    def expand(self, mesh: Mesh) -> Expression:
        return total(
            [
                Derivative(Component(self.field_spectral, (j,)), axis=j)
                for j in range(mesh.dimension)
            ]
        )


@dataclass(frozen=True)
class Laplacian(ComponentwiseOperation):
    """The Laplacian of a spectral field, componentwise."""

    field_spectral: Expression

    @override
    def compute(self, mesh: Mesh, field_spectral: torch.Tensor) -> torch.Tensor:
        return (field_spectral * mesh.wavenumbers_squared).neg_()


@dataclass(frozen=True)
class Curl2D(Composite):
    r"""The scalar curl $\partial_x f_y - \partial_y f_x$ of a 2D spectral field."""

    field_spectral: Expression

    @override
    def expand(self, mesh: Mesh) -> Expression:
        if mesh.dimension != 2:
            raise ValueError(f"Curl2D needs a 2D mesh, got {mesh.dimension}D")
        wavenumbers = Wavenumbers()
        return Scale(Cross2D(wavenumbers, self.field_spectral), factor=1j)


@dataclass(frozen=True)
class Curl3D(Composite):
    """The curl of a 3D spectral vector field."""

    field_spectral: Expression

    @override
    def expand(self, mesh: Mesh) -> Expression:
        if mesh.dimension != 3:
            raise ValueError(f"Curl3D needs a 3D mesh, got {mesh.dimension}D")
        wavenumbers = Wavenumbers()
        return Scale(Cross3D(wavenumbers, self.field_spectral), factor=1j)


@dataclass(frozen=True)
class Project(Composite):
    r"""The divergence-free part $f_i - \kappa_i \kappa_j f_j / \kappa^2$ of a field."""

    field_spectral: Expression

    @override
    def expand(self, mesh: Mesh) -> Expression:
        divergence = Divergence(self.field_spectral)
        potential = divergence * SafeReciprocal(WavenumbersSquared())
        return self.field_spectral + Gradient(potential)


@dataclass(frozen=True)
class RemoveMean(ComponentwiseOperation):
    """A spectral field with its mean mode zeroed."""

    field_spectral: Expression

    @override
    def compute(self, mesh: Mesh, field_spectral: torch.Tensor) -> torch.Tensor:
        return field_spectral * (mesh.wavenumbers_squared != 0)


@dataclass(frozen=True)
class SphericalMask(Operation):
    r"""The mask of the local wavenumbers with $|n| < r N / 2$.

    $r$ is ``radius``, a fraction of the Nyquist wavenumber $N / 2$. The mask
    compares the exact integers $|n|^2$ with $\lceil (r N / 2)^2 (1 - 10^{-12})
    \rceil$, so it is the same in float32 and float64; the relative margin of
    $10^{-12}$ drops a mode on the edge at any $N$, whatever the round-off of $r$,
    such as $2 \sqrt2 / 3$.
    """

    radius: float

    @override
    def compute(self, mesh: Mesh) -> torch.Tensor:
        limit_squared = (self.radius * mesh.points / 2) ** 2 * (1 - 1e-12)
        squared = mesh.integer_wavenumbers_squared
        return (squared < math.ceil(limit_squared)).to(mesh.dtype)


def band_edge(radius: float, points: int, length: float) -> float:
    r"""Return the edge $\kappa_\text{max}$ of the band $|n| < r N / 2$.

    $\kappa_\text{max} = r \frac{2 \pi}{L} \frac{N}{2}$, where $r$ is ``radius``,
    $N$ is ``points`` and $L$ is ``length``.
    """
    return radius * math.pi / length * points


@dataclass(frozen=True)
class SmoothingFilter(Composite):
    r"""The Fourier smoothing $e^{-\alpha (|n| / (N/2))^p}$ of the local wavenumbers.

    $\alpha$ is ``strength`` and $p$ is ``order``.
    """

    strength: float
    order: float

    @override
    def expand(self, mesh: Mesh) -> Expression:
        fractions = IntegerWavenumbers() * Constant(2 / mesh.points)
        powers = Power(SquaredNormVector(fractions), exponent=self.order / 2)
        return Exp(Scale(powers, factor=-self.strength))


@dataclass(frozen=True)
class Plane(ComponentwiseOperation):
    """A copy of the plane at ``index`` along a spatial axis of a 3D field."""

    field_physical: Expression
    axis: int = -1
    index: int = 0

    @override
    def compute(self, mesh: Mesh, field_physical: torch.Tensor) -> torch.Tensor:
        if mesh.dimension != 3:
            raise ValueError(f"plane needs a 3D mesh, got {mesh.dimension}D")
        return mesh.decomposition.gather_plane(
            field_physical, axis=self.axis, index=self.index
        )

    @override
    def axes_after(self, mesh: Mesh, operands: tuple[int, ...]) -> int:
        return mesh.dimension - 1


def plane(
    field_physical: Expression,
    label: str,
    vector: bool = False,
    axis: int = -1,
    index: int = 0,
) -> Request:
    """Return the ``Plane`` of a 3D field, with attributes ``axis`` and ``index``."""
    held = axis % 3
    coordinates = [
        Coordinate(name, f"${name}$", AxisPositions())
        for direction, name in enumerate("xyz")
        if direction != held
    ]
    if vector:
        coordinates.insert(0, component_coordinate(3))
    return Request(
        Plane(field_physical, axis, index),
        label,
        coordinates,
        {
            "axis": Capture("axis", torch.tensor(axis)),
            "index": Capture("index", torch.tensor(index)),
        },
    )


@dataclass(frozen=True)
class ConvolutionPartner(ComponentwiseOperation):
    """The partner $f(n - n')$ of a spectral field at each local $n'$, for $n$."""

    field_spectral: Expression
    wavenumber: tuple[int, ...]

    @override
    def compute(self, mesh: Mesh, field_spectral: torch.Tensor) -> torch.Tensor:
        return mesh.decomposition.convolution_partner(field_spectral, self.wavenumber)


@dataclass(frozen=True)
class ModeValue(ComponentwiseOperation):
    """The coefficient $f(n)$ of a spectral field at the integer wavevector $n$."""

    field_spectral: Expression
    wavenumber: tuple[int, ...]

    @override
    def compute(self, mesh: Mesh, field_spectral: torch.Tensor) -> torch.Tensor:
        mirrored = self.wavenumber[-1] < 0
        stored = [-n if mirrored else n for n in self.wavenumber]
        target = torch.tensor(stored, device=mesh.device)
        target = target.view(-1, *[1] * mesh.dimension)
        mask = (mesh.integer_wavenumbers == target).all(dim=0)
        value = mesh.decomposition.sum(field_spectral * mask)
        return value.conj_physical() if mirrored else value

    @override
    def axes_after(self, mesh: Mesh, operands: tuple[int, ...]) -> int:
        return 0


@dataclass(frozen=True)
class ZeroPlane(ComponentwiseOperation):
    """The plane $n_3 = 0$ of a 3D spectral field, over every $n_1, n_2$, on rank 0."""

    field_spectral: Expression

    @override
    def compute(self, mesh: Mesh, field_spectral: torch.Tensor) -> torch.Tensor:
        return mesh.decomposition.gather(field_spectral)[..., 0].clone()

    @override
    def axes_after(self, mesh: Mesh, operands: tuple[int, ...]) -> int:
        return 2


@dataclass(frozen=True)
class BothHalves(ComponentwiseOperation):
    """The 2D field at every $n$, from its values at $n$ and $-n$ on one half."""

    direct_spectral: Expression
    mirrored_spectral: Expression

    @override
    def compute(
        self,
        mesh: Mesh,
        direct_spectral: torch.Tensor,
        mirrored_spectral: torch.Tensor,
    ) -> torch.Tensor:
        half = mesh.points // 2
        direct = mesh.decomposition.gather(direct_spectral)
        mirrored = mesh.decomposition.gather(mirrored_spectral)
        reflection = -torch.arange(mesh.points, device=direct.device) % mesh.points
        mirrored = mirrored[..., reflection, 1:half].flip(-1)
        return torch.cat([direct, mirrored], dim=-1)

    @override
    def axes_after(self, mesh: Mesh, operands: tuple[int, ...]) -> int:
        return 2
