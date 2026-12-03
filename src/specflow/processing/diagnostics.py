"""Diagnostics of a spectral velocity, and the fields derived from it.

Each global diagnostic is a Parseval sum of the averages module; it reduces the
component and spatial axes and keeps the leading axes. Each local field is built at the
mesh points, for the moments and histograms of the distributions module.
"""

from collections.abc import Sequence

import torch

from specflow.equation import Equation
from specflow.mesh import Mesh
from specflow.processing.averages import parseval_sum, rms
from specflow.terms import State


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


def contribution_spectral(
    equations: Sequence[Equation],
    state: State,
    time: float,
    *,
    equation: str,
    term: str,
) -> torch.Tensor:
    """Return the projected contribution of term ``term`` of equation ``equation``.

    Raises:
        ValueError: No equation has the name ``equation``, or it has no term ``term``.
    """
    for candidate in equations:
        if candidate.name == equation:
            return candidate.contribution(term, state, time)
    raise ValueError(f"no equation named {equation!r}")


def enstrophy(mesh: Mesh, velocity_spectral: torch.Tensor) -> torch.Tensor:
    r"""Return the enstrophy $\tfrac12 \langle \omega^2 \rangle$, in 2D or 3D."""
    vorticity = vorticity_spectral(mesh, velocity_spectral)
    return parseval_sum(mesh, _vorticity_squared(mesh, vorticity)).mul_(0.5)


def divergence_rms(mesh: Mesh, velocity_spectral: torch.Tensor) -> torch.Tensor:
    """Return the root mean square of the divergence."""
    return rms(mesh, mesh.divergence(velocity_spectral))


def velocity_gradient_spectral(
    mesh: Mesh, velocity_spectral: torch.Tensor
) -> torch.Tensor:
    r"""Return the velocity gradient $\partial_j u_i$, $j$ the last component axis."""
    return mesh.gradient(velocity_spectral)


def vorticity_spectral(mesh: Mesh, velocity_spectral: torch.Tensor) -> torch.Tensor:
    r"""Return the vorticity: $\partial_x u_y - \partial_y u_x$ in 2D, a vector in 3D.

    It raises a ``ValueError`` on a 1D mesh.
    """
    if mesh.dimension == 2:
        return mesh.curl_2d(velocity_spectral)
    if mesh.dimension == 3:
        return mesh.curl_3d(velocity_spectral)
    raise ValueError(f"vorticity needs a 2D or 3D mesh, got {mesh.dimension}D")


def longitudinal_derivatives_physical(
    mesh: Mesh, velocity_spectral: torch.Tensor
) -> torch.Tensor:
    r"""Return the longitudinal derivatives $\partial_i u_i$ at the mesh points.

    There is no sum over $i$: the component axis holds one derivative per component.
    """
    derivatives_spectral = velocity_spectral * mesh.derivative_wavenumbers
    return mesh.decomposition.to_physical(derivatives_spectral.mul_(1j))


def transverse_derivatives_physical(
    mesh: Mesh, velocity_spectral: torch.Tensor
) -> torch.Tensor:
    r"""Return the transverse derivatives $\partial_j u_i$ at the mesh points.

    The pairs $i \ne j$ lie on one component axis of size $d (d - 1)$, in row-major
    order of $(i, j)$.
    """
    d = mesh.dimension
    gradient_spectral = mesh.gradient(velocity_spectral).flatten(-d - 2, -d - 1)
    pairs = [i * d + j for i in range(d) for j in range(d) if i != j]
    index = torch.tensor(pairs, device=gradient_spectral.device)
    off_diagonal_spectral = gradient_spectral.index_select(-d - 1, index)
    return mesh.decomposition.to_physical(off_diagonal_spectral)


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
    return _vorticity_squared(mesh, vorticity_physical).mul_(0.5)


def _squared_norm(mesh: Mesh, vector: torch.Tensor) -> torch.Tensor:
    return vector.abs().square_().sum(dim=-mesh.dimension - 1)


def _vorticity_squared(mesh: Mesh, vorticity: torch.Tensor) -> torch.Tensor:
    if mesh.dimension == 3:
        return _squared_norm(mesh, vorticity)
    return vorticity.abs().square_()
