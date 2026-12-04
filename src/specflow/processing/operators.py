"""Generic operators on fields: transforms between spaces, derivatives and slices.

Each operator has one operator input, the field it applies to, and goes through the
mesh and its decomposition.
"""

import torch

from specflow.mesh import Mesh


def to_physical(mesh: Mesh, field_spectral: torch.Tensor) -> torch.Tensor:
    """Return a field at the mesh points."""
    return mesh.decomposition.to_physical(field_spectral)


def to_spectral(mesh: Mesh, field_physical: torch.Tensor) -> torch.Tensor:
    """Return the Fourier coefficients of a field."""
    return mesh.decomposition.to_spectral(field_physical)


def gradient(mesh: Mesh, field_spectral: torch.Tensor) -> torch.Tensor:
    r"""Return the gradient $\partial_j f_i$, with $j$ the last component axis."""
    return mesh.gradient(field_spectral)


def divergence(mesh: Mesh, field_spectral: torch.Tensor) -> torch.Tensor:
    """Return the divergence, contracting the last component axis."""
    return mesh.divergence(field_spectral)


def curl(mesh: Mesh, field_spectral: torch.Tensor) -> torch.Tensor:
    """Return the curl of a vector field: a scalar in 2D, a vector in 3D.

    It raises a ``ValueError`` on a 1D mesh.
    """
    if mesh.dimension == 2:
        return mesh.curl_2d(field_spectral)
    if mesh.dimension == 3:
        return mesh.curl_3d(field_spectral)
    raise ValueError(f"curl needs a 2D or 3D mesh, got {mesh.dimension}D")


def z_slice(
    mesh: Mesh, field_physical: torch.Tensor, *, index: int = 0
) -> torch.Tensor:
    """Return a copy of the plane at ``index`` along the last spatial axis.

    The copy holds only the plane, so that it does not keep the whole field alive.
    """
    return field_physical[..., index].clone()
