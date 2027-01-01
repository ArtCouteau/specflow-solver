"""The arrays of the plan's mesh, read as geometry leaves."""

from dataclasses import dataclass
from typing import override

import torch

from specflow.graph.expressions import Geometry, Operation
from specflow.mesh import Mesh


@dataclass(frozen=True)
class IntegerWavenumbers(Geometry):
    """The integer wavenumbers $n$ of the local modes, as int64, on a first axis."""

    @override
    def read(self, mesh: Mesh) -> torch.Tensor:
        return mesh.integer_wavenumbers


@dataclass(frozen=True)
class IntegerWavenumbersSquared(Geometry):
    """The exact integers $|n|^2$ of the local modes, as int64."""

    @override
    def read(self, mesh: Mesh) -> torch.Tensor:
        return mesh.integer_wavenumbers_squared


@dataclass(frozen=True)
class ParsevalWeights(Geometry):
    r"""The weight of each local mode in a sum over the full spectrum, 1 or 2."""

    @override
    def read(self, mesh: Mesh) -> torch.Tensor:
        return mesh.parseval_weights


@dataclass(frozen=True)
class Coordinates(Geometry):
    """The coordinates $x$ of the local mesh points, on a first axis."""

    @override
    def read(self, mesh: Mesh) -> torch.Tensor:
        return mesh.coordinates()


@dataclass(frozen=True)
class AxisPositions(Operation):
    """The positions of the mesh points along any spatial axis, over the whole mesh."""

    @override
    def compute(self, mesh: Mesh) -> torch.Tensor:
        positions = torch.arange(mesh.points, dtype=mesh.dtype, device=mesh.device)
        return positions.mul_(mesh.spacing)


@dataclass(frozen=True)
class Wavenumbers(Geometry):
    r"""The wavenumbers $\kappa = 2 \pi n / L$ of the local modes, on a first axis."""

    @override
    def read(self, mesh: Mesh) -> torch.Tensor:
        return mesh.wavenumbers


@dataclass(frozen=True)
class WavenumbersSquared(Geometry):
    r"""The squared wavenumbers $\kappa^2$ of the local modes."""

    @override
    def read(self, mesh: Mesh) -> torch.Tensor:
        return mesh.wavenumbers_squared
