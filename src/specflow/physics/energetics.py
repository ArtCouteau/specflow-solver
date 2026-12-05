"""Energies, dissipation and enstrophy of a spectral velocity, global and local.

Each global diagnostic is a Parseval sum of ``numerics.averages``; it reduces the
component and spatial axes and keeps the leading axes. Each local field is built at the
mesh points, for the moments and histograms of ``numerics.distributions``.
"""

import torch

from specflow.mesh import Mesh
from specflow.numerics.averages import parseval_sum
from specflow.physics.kinematics import vorticity_spectral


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
