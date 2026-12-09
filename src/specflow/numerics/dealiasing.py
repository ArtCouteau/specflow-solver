"""The exact removal of aliasing errors from quadratic products."""

from abc import abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from typing import ClassVar, override

from specflow.graph.expressions import Composite, Expression
from specflow.mesh import Mesh
from specflow.numerics.spectral import SphericalMask, ToPhysical, ToSpectral

type Bilinear = Callable[[Expression, Expression], Expression]


@dataclass(frozen=True)
class DealiasedProduct(Composite):
    """A bilinear pointwise map of two spectral fields, free of aliasing errors.

    A field passed as both factors is transformed once. Each product keeps the
    band $|n| < r N / 2$, $r$ being its ``radius``, a fraction of the Nyquist
    wavenumber $N / 2$.
    """

    radius: ClassVar[float]

    first_spectral: Expression
    second_spectral: Expression
    bilinear: Bilinear

    @abstractmethod
    @override
    def expand(self, mesh: Mesh) -> Expression: ...


@dataclass(frozen=True)
class TwoThirdsProduct(DealiasedProduct):
    """The 2/3 rule: a spherical truncation of the product to $|n| < N/3$."""

    radius: ClassVar[float] = 2 / 3

    @override
    def expand(self, mesh: Mesh) -> Expression:
        first_physical = ToPhysical(self.first_spectral)
        second_physical = ToPhysical(self.second_spectral)
        product_physical = self.bilinear(first_physical, second_physical)
        return ToSpectral(product_physical) * SphericalMask(self.radius)
