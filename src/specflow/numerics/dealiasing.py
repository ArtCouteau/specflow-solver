"""The exact removal of aliasing errors from quadratic products."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import override

from specflow.graph.expressions import Composite, Expression
from specflow.mesh import Mesh
from specflow.numerics.operations import SphericalMask, ToPhysical, ToSpectral

type Flux = Callable[[Expression, Expression], Expression]


class TwoThirdsDealiasing:
    """The 2/3 rule: a spherical truncation of a quadratic product to $|n| < N/3$.

    Only the product is truncated, never its factors, so a state band-limited to
    $|n| < N/3$ keeps its products free of aliasing.
    """

    def __init__(self, mesh: Mesh) -> None:
        self._radius = mesh.points / 3

    def product(
        self, flux: Flux, first_spectral: Expression, second_spectral: Expression
    ) -> Expression:
        """Return the dealiased quadratic product of two spectral fields.

        ``flux`` is the operation, such as ``Outer`` or ``Multiply``, that builds the
        product of the two factors in physical space. A field passed as both factors is
        transformed once, the two transforms being equal expressions.
        """
        return DealiasedProduct(first_spectral, second_spectral, flux, self._radius)


@dataclass(frozen=True)
class DealiasedProduct(Composite):
    """A quadratic product of two spectral fields, truncated to $|n| < r$.

    ``flux`` builds the product of the factors at the mesh points, and $r$ is
    ``radius``.
    """

    first_spectral: Expression
    second_spectral: Expression
    flux: Flux
    radius: float

    @override
    def expand(self, mesh: Mesh) -> Expression:
        first_physical = ToPhysical(self.first_spectral)
        second_physical = ToPhysical(self.second_spectral)
        product_physical = self.flux(first_physical, second_physical)
        return ToSpectral(product_physical) * SphericalMask(self.radius)
