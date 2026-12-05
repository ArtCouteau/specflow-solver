r"""Spatial averages $\langle \cdot \rangle$, at the mesh points or as Parseval sums.

Each average reduces the spatial axes, through the decomposition, and keeps the others.
``component_axes`` is the number of component axes, summed over as $i$: 0 for a
scalar, 1 for a vector.
"""

import torch

from specflow.mesh import Mesh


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
