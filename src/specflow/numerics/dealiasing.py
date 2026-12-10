"""The exact removal of aliasing errors from quadratic products."""

import math
from abc import abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from typing import ClassVar, override

from specflow.graph.expressions import Composite, Expression, Scale
from specflow.mesh import Mesh
from specflow.numerics.components import ComponentSum
from specflow.numerics.elementwise import Conjugate, Exp
from specflow.numerics.geometry import Wavenumbers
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


@dataclass(frozen=True)
class PhaseShiftProduct(DealiasedProduct):
    r"""Phase shifting: the mean of the product and of the product shifted by $h/2$.

    The factors are shifted by $h/2$ in every direction and their product
    shifted back, which cancels the aliases displaced by $N$ in an odd number
    of directions; the truncation to $|n| < \sqrt2 N / 3$ removes the rest.
    """

    radius: ClassVar[float] = 2 * math.sqrt(2) / 3

    @override
    def expand(self, mesh: Mesh) -> Expression:
        phase = self._phase(mesh)
        first_physical = ToPhysical(self.first_spectral)
        second_physical = ToPhysical(self.second_spectral)
        product_physical = self.bilinear(first_physical, second_physical)
        shifted_first_physical = ToPhysical(self.first_spectral * phase)
        shifted_second_physical = ToPhysical(self.second_spectral * phase)
        shifted_physical = self.bilinear(
            shifted_first_physical, shifted_second_physical
        )
        shifted_spectral = ToSpectral(shifted_physical) * Conjugate(phase)
        average_spectral = Scale(ToSpectral(product_physical) + shifted_spectral, 0.5)
        return average_spectral * SphericalMask(self.radius)

    @staticmethod
    def _phase(mesh: Mesh) -> Expression:
        r"""The shift $e^{i h \sum_j \kappa_j / 2}$ by $h/2$ in every direction."""
        return Exp(Scale(ComponentSum(Wavenumbers()), factor=0.5j * mesh.spacing))
