r"""Spectral data on a list of modes: its tables, and the operations that shape it.

The modes are those with ``inner_radius`` $< |\kappa| \le$ ``radius`` of the real
FFT's half space, listed once each as the $S$ stored modes. The paired modes, those
with $\kappa_z = 0$, have their conjugate modes $-n$ stored too, as their partners.
Each table is a geometry node with the two radii as parameters, on the CPU but for
the local indices, which are on the mesh's device.
"""

import math
from dataclasses import dataclass
from typing import override

import torch

from specflow.graph.expressions import Expression, Geometry, Operation
from specflow.mesh import Mesh, integer_wavenumbers


@dataclass(frozen=True)
class SparseIndices(Geometry):
    """The global integer indices of the stored modes, of shape $(d, S)$."""

    inner_radius: float
    radius: float

    @override
    def read(self, mesh: Mesh) -> torch.Tensor:
        return _selected(mesh, self.inner_radius, self.radius).nonzero().T


@dataclass(frozen=True)
class SparseDirections(Geometry):
    r"""The unit directions $\hat\kappa$ of the stored modes, of shape $(d, S)$."""

    inner_radius: float
    radius: float

    @override
    def read(self, mesh: Mesh) -> torch.Tensor:
        integers = integer_wavenumbers(mesh.points, mesh.dimension)
        vectors = integers[:, _selected(mesh, self.inner_radius, self.radius)].to(
            mesh.dtype
        )
        return vectors.div_(vectors.square().sum(dim=0).sqrt_())


@dataclass(frozen=True)
class SparsePaired(Geometry):
    """The positions, among the stored modes, of the paired modes."""

    inner_radius: float
    radius: float

    @override
    def read(self, mesh: Mesh) -> torch.Tensor:
        indices = _selected(mesh, self.inner_radius, self.radius).nonzero()
        return (indices[:, -1] == 0).nonzero().squeeze(1)


@dataclass(frozen=True)
class SparsePartners(Geometry):
    """The positions, among the stored modes, of the partners of the paired modes."""

    inner_radius: float
    radius: float

    @override
    def read(self, mesh: Mesh) -> torch.Tensor:
        selected = _selected(mesh, self.inner_radius, self.radius)
        positions = torch.full(selected.shape, -1, dtype=torch.int64)
        positions[selected] = torch.arange(int(selected.sum().item()))
        indices = selected.nonzero()
        paired = indices[indices[:, -1] == 0]
        partners = (mesh.points - paired).remainder_(mesh.points)
        partners[:, -1] = 0
        return positions[tuple(partners.unbind(dim=1))]


@dataclass(frozen=True)
class SparseLocalModes(Geometry):
    """The positions, among the stored modes, of this rank's modes."""

    inner_radius: float
    radius: float

    @override
    def read(self, mesh: Mesh) -> torch.Tensor:
        return _local_modes(
            mesh, _selected(mesh, self.inner_radius, self.radius).nonzero()
        )


@dataclass(frozen=True)
class SparseLocalIndices(Geometry):
    """The indices of this rank's modes in its spectral block, of shape $(d, S_r)$.

    They are on the mesh's device.
    """

    inner_radius: float
    radius: float

    @override
    def read(self, mesh: Mesh) -> torch.Tensor:
        indices = _selected(mesh, self.inner_radius, self.radius).nonzero()
        slices = mesh.decomposition.spectral_slices
        starts = torch.tensor([block.start for block in slices]).unsqueeze(1)
        local = indices[_local_modes(mesh, indices)].T.sub(starts)
        return local.to(mesh.device)


@dataclass(frozen=True)
class ComplexFromPairs(Operation):
    """The complex coefficients of the given ``shape`` $(d, S)$, from real pairs."""

    values: Expression
    shape: tuple[int, ...]

    @override
    def compute(self, mesh: Mesh, values: torch.Tensor) -> torch.Tensor:
        return torch.view_as_complex(values.view(*self.shape, 2)).clone()


@dataclass(frozen=True)
class RemoveAlong(Operation):
    r"""The coefficients $c - \hat\kappa (\hat\kappa \cdot c)$ of each mode.

    The coefficients and the unit ``directions`` $\hat\kappa$ have shape $(d, S)$.
    """

    coefficients: Expression
    directions: Expression

    @override
    def compute(
        self, mesh: Mesh, coefficients: torch.Tensor, directions: torch.Tensor
    ) -> torch.Tensor:
        along = (directions * coefficients).sum(dim=0)
        return (directions * along).neg_().add_(coefficients)


@dataclass(frozen=True)
class SymmetrizeConjugates(Operation):
    r"""The variance-preserving symmetrization $(c + \overline{c_p}) / \sqrt{2}$.

    It acts on the coefficients, of shape $(d, S)$, of the ``paired`` modes, with
    $c_p$ the coefficients of their ``partners``, so that each value keeps its
    variance; other modes are unchanged.
    """

    coefficients: Expression
    partners: Expression
    paired: Expression

    @override
    def compute(
        self,
        mesh: Mesh,
        coefficients: torch.Tensor,
        partners: torch.Tensor,
        paired: torch.Tensor,
    ) -> torch.Tensor:
        symmetric = coefficients[:, partners].conj_physical_()
        symmetric.add_(coefficients[:, paired]).mul_(math.sqrt(0.5))
        result = coefficients.clone()
        result[:, paired] = symmetric
        return result


@dataclass(frozen=True)
class Scatter(Operation):
    """The dense spectral field, on the mesh's device, of this rank's modes.

    The coefficients have shape $(d, S)$.
    """

    coefficients: Expression
    local_modes: Expression
    local_indices: Expression

    @override
    def compute(
        self,
        mesh: Mesh,
        coefficients: torch.Tensor,
        local_modes: torch.Tensor,
        local_indices: torch.Tensor,
    ) -> torch.Tensor:
        field_spectral = torch.zeros(
            (*coefficients.shape[:-1], *mesh.spectral_shape),
            dtype=mesh.complex_dtype,
            device=mesh.device,
        )
        index = (slice(None), *local_indices.unbind(dim=0))
        field_spectral[index] = coefficients[:, local_modes].to(mesh.device)
        return field_spectral


def _selected(mesh: Mesh, inner_radius: float, radius: float) -> torch.Tensor:
    integers = integer_wavenumbers(mesh.points, mesh.dimension)
    magnitudes = integers.square().sum(dim=0).to(torch.float64).sqrt_()
    scale = (1 + 1e-10) * mesh.length / (2 * math.pi)
    selected = (magnitudes > inner_radius * scale).logical_and_(
        magnitudes <= radius * scale
    )
    if not bool(selected.any().item()):
        raise ValueError(
            f"selects no mode between wavenumbers {inner_radius} and {radius}"
        )
    nyquist = (integers.abs() == mesh.points // 2).any(dim=0)
    if bool(selected.logical_and(nyquist).any().item()):
        nyquist_wavenumber = math.pi * mesh.points / mesh.length
        raise ValueError(
            f"the modes within wavenumber {radius} reach the Nyquist modes "
            f"at wavenumber {nyquist_wavenumber}"
        )
    return selected


def _local_modes(mesh: Mesh, indices: torch.Tensor) -> torch.Tensor:
    inside = torch.ones(len(indices), dtype=torch.bool)
    for axis, block in enumerate(mesh.decomposition.spectral_slices):
        column = indices[:, axis]
        inside.logical_and_(column >= block.start).logical_and_(column < block.stop)
    return inside.nonzero().squeeze(1)
