r"""Spatial averages $\langle \cdot \rangle$ of spectral fields.

Each average is a Parseval sum with no FFT; it reduces the component and spatial
axes and keeps the leading axes. ``component_axes`` is the number of component
axes, summed over as $i$: 0 for a scalar, 1 for a vector.
"""

import torch

from specflow.mesh import Mesh


def mean_square(
    mesh: Mesh,
    field_spectral: torch.Tensor,
    component_axes: int = 0,
    multiplier: torch.Tensor | None = None,
) -> torch.Tensor:
    r"""Return the mean square $\langle f_i f_i \rangle$ of a field.

    A ``multiplier`` $m(\boldsymbol\kappa)$ weights each wavenumber, giving
    $\sum_{\boldsymbol\kappa} m |\hat f_i|^2$.
    """
    density_spectral = field_spectral.abs().square_().mul_(mesh.parseval_weights)
    if multiplier is not None:
        density_spectral.mul_(multiplier)
    density_spectral = _sum_components(mesh, density_spectral, component_axes)
    return mesh.decomposition.sum(density_spectral)


def inner(
    mesh: Mesh,
    first_spectral: torch.Tensor,
    second_spectral: torch.Tensor,
    component_axes: int = 0,
) -> torch.Tensor:
    r"""Return the inner product $\langle f_i g_i \rangle$ of two fields."""
    product_spectral = torch.mul(first_spectral.conj(), second_spectral)
    density_spectral = _sum_components(mesh, product_spectral.real, component_axes)
    return mesh.decomposition.sum(density_spectral.mul_(mesh.parseval_weights))


def rms(
    mesh: Mesh, field_spectral: torch.Tensor, component_axes: int = 0
) -> torch.Tensor:
    r"""Return the root mean square $\langle f_i f_i \rangle^{1/2}$ of a field."""
    return mean_square(mesh, field_spectral, component_axes).sqrt_()


def relative_error(
    mesh: Mesh,
    field_spectral: torch.Tensor,
    reference_spectral: torch.Tensor,
    component_axes: int = 0,
) -> torch.Tensor:
    r"""Return the relative L2 error $\|f - r\| / \|r\|$ of a field against a reference.

    The norms are root mean squares, $\|f\| = \langle f_i f_i \rangle^{1/2}$.
    """
    difference = mean_square(mesh, field_spectral - reference_spectral, component_axes)
    reference = mean_square(mesh, reference_spectral, component_axes)
    return difference.div_(reference).sqrt_()


def _sum_components(
    mesh: Mesh, field: torch.Tensor, component_axes: int
) -> torch.Tensor:
    if not component_axes:
        return field
    component_dims = tuple(range(-mesh.dimension - component_axes, -mesh.dimension))
    return field.sum(dim=component_dims)
