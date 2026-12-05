r"""Spatial averages $\langle \cdot \rangle$, at the mesh points or as Parseval sums.

Each average reduces the spatial axes, through the decomposition, and keeps the others.
``component_axes`` is the number of component axes, summed over as $i$: 0 for a
scalar, 1 for a vector.
"""

from dataclasses import dataclass
from typing import override

import torch

from specflow.expressions import Composite, Expression, Operation
from specflow.mesh import Mesh
from specflow.numerics.operations import ComponentSum, SquaredMagnitude, SquaredNorm


def volume_average(mesh: Mesh, field_physical: torch.Tensor) -> torch.Tensor:
    r"""Return the mean $\langle f \rangle$ of a field over the mesh points."""
    return mesh.decomposition.sum(field_physical).div_(mesh.points**mesh.dimension)


def parseval_sum(mesh: Mesh, field_spectral: torch.Tensor) -> torch.Tensor:
    r"""Return the sum $\sum_n f(n)$ over every wavenumber of one value per wavenumber.

    The values must satisfy $f(-n) = f(n)$, as $|\hat g|^2$ does for a real $g$: a
    field holds only the wavenumbers with $n_d \ge 0$, and a value off the planes
    $n_d = 0$ and $n_d = N / 2$ also stands for its mirror. The sum of $|\hat g|^2$ is
    then $\langle g^2 \rangle$.
    """
    return mesh.decomposition.sum(field_spectral * mesh.parseval_weights)


def rms(
    mesh: Mesh, field_spectral: torch.Tensor, *, component_axes: int = 0
) -> torch.Tensor:
    r"""Return the root mean square $\langle f_i f_i \rangle^{1/2}$ of a field."""
    return _mean_square(mesh, field_spectral, component_axes).sqrt_()


def relative_error(
    mesh: Mesh,
    field_spectral: torch.Tensor,
    reference_spectral: torch.Tensor,
    *,
    component_axes: int = 0,
) -> torch.Tensor:
    r"""Return the relative L2 error $\|f - r\| / \|r\|$ of a field against a reference.

    The norms are root mean squares, $\|f\| = \langle f_i f_i \rangle^{1/2}$.
    """
    difference = _mean_square(mesh, field_spectral - reference_spectral, component_axes)
    reference = _mean_square(mesh, reference_spectral, component_axes)
    return difference.div_(reference).sqrt_()


def _mean_square(
    mesh: Mesh, field_spectral: torch.Tensor, component_axes: int
) -> torch.Tensor:
    squares_spectral = field_spectral.abs().square_()
    if component_axes:
        component_dims = tuple(range(-mesh.dimension - component_axes, -mesh.dimension))
        squares_spectral = squares_spectral.sum(dim=component_dims)
    return parseval_sum(mesh, squares_spectral)


@dataclass(frozen=True)
class VolumeAverage(Operation):
    r"""The mean $\langle f \rangle$ of a field over the mesh points."""

    field_physical: Expression

    @override
    def compute(self, mesh: Mesh, field_physical: torch.Tensor) -> torch.Tensor:
        return mesh.decomposition.sum(field_physical).div_(mesh.points**mesh.dimension)


@dataclass(frozen=True)
class ParsevalSum(Operation):
    r"""The sum $\sum_n f(n)$ over every wavenumber of one value per wavenumber.

    The values must satisfy $f(-n) = f(n)$, as $|\hat g|^2$ does for a real $g$: a
    field holds only the wavenumbers with $n_d \ge 0$, and a value off the planes
    $n_d = 0$ and $n_d = N / 2$ also stands for its mirror. The sum of $|\hat g|^2$ is
    then $\langle g^2 \rangle$.
    """

    field_spectral: Expression

    @override
    def compute(self, mesh: Mesh, field_spectral: torch.Tensor) -> torch.Tensor:
        return mesh.decomposition.sum(field_spectral * mesh.parseval_weights)


@dataclass(frozen=True)
class Maximum(Operation):
    r"""The maximum $\max f$ of a field over the mesh points."""

    field_physical: Expression

    @override
    def compute(self, mesh: Mesh, field_physical: torch.Tensor) -> torch.Tensor:
        return mesh.decomposition.max(field_physical)


@dataclass(frozen=True)
class Rms(Composite):
    r"""The root mean square $\langle f_i f_i \rangle^{1/2}$ of a spectral field."""

    field_spectral: Expression
    component_axes: int = 0

    @override
    def expand(self, mesh: Mesh) -> Expression:
        return _mean_square_of(self.field_spectral, self.component_axes) ** 0.5


@dataclass(frozen=True)
class RelativeError(Composite):
    r"""The relative L2 error $\|f - r\| / \|r\|$ of a spectral field.

    The norms are root mean squares, $\|f\| = \langle f_i f_i \rangle^{1/2}$, and $r$
    is ``reference_spectral``.
    """

    field_spectral: Expression
    reference_spectral: Expression
    component_axes: int = 0

    @override
    def expand(self, mesh: Mesh) -> Expression:
        difference = self.field_spectral - self.reference_spectral
        squares = _mean_square_of(difference, self.component_axes)
        reference = _mean_square_of(self.reference_spectral, self.component_axes)
        return (squares / reference) ** 0.5


def _mean_square_of(field_spectral: Expression, component_axes: int) -> Expression:
    if not component_axes:
        return ParsevalSum(SquaredMagnitude(field_spectral))
    squares = SquaredNorm(field_spectral)
    for _ in range(component_axes - 1):
        squares = ComponentSum(squares)
    return ParsevalSum(squares)
