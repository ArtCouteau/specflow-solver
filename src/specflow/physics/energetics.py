"""Energies, dissipation and enstrophy of a spectral velocity, global and local.

Each global diagnostic is a Parseval sum of ``numerics.averages``; it reduces the
component and spatial axes and keeps the leading axes. Each local field is built at the
mesh points, for the moments and histograms of ``numerics.distributions``.
"""

from dataclasses import dataclass
from typing import override

import torch

from specflow.expressions import Composite, Expression
from specflow.mesh import Mesh
from specflow.numerics.averages import ParsevalSum, parseval_sum
from specflow.numerics.operations import (
    Contraction,
    RemoveMean,
    SquaredMagnitude,
    SquaredNorm,
    WavenumbersSquared,
)
from specflow.physics.kinematics import (
    StrainRateTensorPhysical,
    VorticitySpectral,
    vorticity_spectral,
)


def kinetic_energy(mesh: Mesh, velocity_spectral: torch.Tensor) -> torch.Tensor:
    r"""Return the kinetic energy $\tfrac12 \langle u_i u_i \rangle$."""
    return parseval_sum(mesh, _squared_norm(mesh, velocity_spectral)).mul_(0.5)


def fluctuation_kinetic_energy(
    mesh: Mesh, velocity_spectral: torch.Tensor
) -> torch.Tensor:
    r"""Return the kinetic energy of the fluctuation, without the mean mode.

    It is $\tfrac12 \langle u'_i u'_i \rangle$.
    """
    squares_spectral = _squared_norm(mesh, velocity_spectral)
    squares_spectral.mul_(mesh.wavenumbers_squared != 0)
    return parseval_sum(mesh, squares_spectral).mul_(0.5)


def dissipation_rate(
    mesh: Mesh, velocity_spectral: torch.Tensor, viscosity: float
) -> torch.Tensor:
    r"""Return the dissipation rate $\nu \langle \partial_j u_i \partial_j u_i \rangle$.

    It is exactly minus the energy contribution of diffusion,
    $\nu \langle u_i \nabla^2 u_i \rangle$, the Nyquist modes included, and equals
    $2 \nu \langle S_{ij} S_{ij} \rangle$ for a divergence-free velocity whose
    Nyquist modes vanish, since the strain rate leaves them out.
    """
    squares_spectral = _squared_norm(mesh, velocity_spectral)
    squares_spectral.mul_(mesh.wavenumbers_squared)
    return parseval_sum(mesh, squares_spectral).mul_(viscosity)


def enstrophy(mesh: Mesh, velocity_spectral: torch.Tensor) -> torch.Tensor:
    r"""Return the enstrophy $\tfrac12 \langle \omega^2 \rangle$, in 2D or 3D."""
    squares_spectral = _vorticity_squared(
        mesh, vorticity_spectral(mesh, velocity_spectral)
    )
    return parseval_sum(mesh, squares_spectral).mul_(0.5)


def dissipation_physical(
    mesh: Mesh, velocity_gradient_physical: torch.Tensor, viscosity: float
) -> torch.Tensor:
    r"""Return the local dissipation $2 \nu S_{ij} S_{ij}$ at the mesh points.

    $S_{ij} = \tfrac12 (\partial_j u_i + \partial_i u_j)$ is the strain rate.
    """
    d = mesh.dimension
    component_dims = (-d - 2, -d - 1)
    twice_strain_physical = (
        velocity_gradient_physical
        + velocity_gradient_physical.transpose(*component_dims)
    )
    return twice_strain_physical.square_().sum(dim=component_dims).mul_(0.5 * viscosity)


def enstrophy_physical(mesh: Mesh, vorticity_physical: torch.Tensor) -> torch.Tensor:
    r"""Return the local enstrophy $\tfrac12 \omega^2$ at the mesh points.

    The vorticity is a scalar in 2D and a vector in 3D.
    """
    squares_physical = vorticity_physical.square()
    if mesh.dimension == 3:
        squares_physical = squares_physical.sum(dim=-4)
    return squares_physical.mul_(0.5)


def _squared_norm(mesh: Mesh, vector_spectral: torch.Tensor) -> torch.Tensor:
    return vector_spectral.abs().square_().sum(dim=-mesh.dimension - 1)


def _vorticity_squared(mesh: Mesh, vorticity_spectral: torch.Tensor) -> torch.Tensor:
    if mesh.dimension == 3:
        return _squared_norm(mesh, vorticity_spectral)
    return vorticity_spectral.abs().square_()


@dataclass(frozen=True)
class KineticEnergy(Composite):
    r"""The kinetic energy $\tfrac12 \langle u_i u_i \rangle$."""

    velocity_spectral: Expression

    @override
    def expand(self, mesh: Mesh) -> Expression:
        return 0.5 * ParsevalSum(SquaredNorm(self.velocity_spectral))


@dataclass(frozen=True)
class FluctuationKineticEnergy(Composite):
    r"""The kinetic energy $\tfrac12 \langle u'_i u'_i \rangle$ of the fluctuation."""

    velocity_spectral: Expression

    @override
    def expand(self, mesh: Mesh) -> Expression:
        return 0.5 * ParsevalSum(RemoveMean(SquaredNorm(self.velocity_spectral)))


@dataclass(frozen=True)
class DissipationRate(Composite):
    r"""The dissipation rate $\nu \langle \partial_j u_i \partial_j u_i \rangle$.

    It is exactly minus the energy contribution of diffusion,
    $\nu \langle u_i \nabla^2 u_i \rangle$, the Nyquist modes included, and equals
    $2 \nu \langle S_{ij} S_{ij} \rangle$ for a divergence-free velocity whose
    Nyquist modes vanish, since the strain rate leaves them out.
    """

    velocity_spectral: Expression
    viscosity: float

    @override
    def expand(self, mesh: Mesh) -> Expression:
        squares = SquaredNorm(self.velocity_spectral) * WavenumbersSquared()
        return self.viscosity * ParsevalSum(squares)


@dataclass(frozen=True)
class Enstrophy(Composite):
    r"""The enstrophy $\tfrac12 \langle \omega^2 \rangle$, in 2D or 3D."""

    velocity_spectral: Expression

    @override
    def expand(self, mesh: Mesh) -> Expression:
        vorticity = VorticitySpectral(self.velocity_spectral)
        return 0.5 * ParsevalSum(_squared(mesh, vorticity))


@dataclass(frozen=True)
class DissipationPhysical(Composite):
    r"""The local dissipation $2 \nu S_{ij} S_{ij}$ at the mesh points."""

    velocity_gradient_physical: Expression
    viscosity: float

    @override
    def expand(self, mesh: Mesh) -> Expression:
        strain = StrainRateTensorPhysical(self.velocity_gradient_physical)
        return 2 * self.viscosity * Contraction(strain, strain)


@dataclass(frozen=True)
class EnstrophyPhysical(Composite):
    r"""The local enstrophy $\tfrac12 \omega^2$ at the mesh points.

    The vorticity is a scalar in 2D and a vector in 3D.
    """

    vorticity_physical: Expression

    @override
    def expand(self, mesh: Mesh) -> Expression:
        return 0.5 * _squared(mesh, self.vorticity_physical)


def _squared(mesh: Mesh, vorticity: Expression) -> Expression:
    if mesh.dimension == 3:
        return SquaredNorm(vorticity)
    return SquaredMagnitude(vorticity)
