"""Generic operators on fields: transforms between spaces, derivatives and planes.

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


def plane(
    mesh: Mesh, field_physical: torch.Tensor, *, axis: int = -1, index: int = 0
) -> torch.Tensor:
    """Return a copy of the plane at ``index`` along a spatial axis of a 3D mesh.

    ``axis`` counts the spatial axes. The leading and component axes are kept, and the
    copy holds only the plane, complete on rank 0, so that it does not keep the whole
    field alive. It raises a ``ValueError`` on a mesh that is not 3D.
    """
    if mesh.dimension != 3:
        raise ValueError(f"plane needs a 3D mesh, got {mesh.dimension}D")
    return mesh.decomposition.gather_plane(field_physical, axis=axis, index=index)
