"""The exact removal of aliasing errors from quadratic products."""

import math
from collections.abc import Callable

import torch

from specflow.mesh import Mesh


class TwoThirdsDealiasing:
    """The 2/3 rule: a spherical truncation of a quadratic product to $|n| < N/3$.

    Only the product is truncated, never its factors, so a state band-limited to
    $|n| < N/3$ keeps its products free of aliasing.
    """

    def __init__(self, mesh: Mesh) -> None:
        self._decomposition = mesh.decomposition
        integers = mesh.wavenumbers.mul(mesh.length / (2 * math.pi)).round_()
        integers_squared = integers.square_().sum(dim=0)
        self._mask = (9 * integers_squared < mesh.points**2).to(mesh.dtype)

    def product(
        self,
        operation: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
        first_spectral: torch.Tensor,
        second_spectral: torch.Tensor,
    ) -> torch.Tensor:
        """Return the dealiased quadratic product of two spectral fields.

        ``operation`` takes the two factors in physical space and returns their
        product. A tensor passed as both factors is transformed once.
        """
        first_physical = self._decomposition.to_physical(first_spectral)
        if second_spectral is first_spectral:
            second_physical = first_physical
        else:
            second_physical = self._decomposition.to_physical(second_spectral)
        product_physical = operation(first_physical, second_physical)
        return self._decomposition.to_spectral(product_physical).mul_(self._mask)
