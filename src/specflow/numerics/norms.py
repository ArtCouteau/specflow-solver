r"""Norms: root mean squares and relative errors."""

from dataclasses import dataclass
from typing import override

from specflow.graph.expressions import Composite, Expression
from specflow.mesh import Mesh
from specflow.numerics.component_axes import SquaredNormVector
from specflow.numerics.elementwise import SquaredNormScalar
from specflow.numerics.reductions import ParsevalSum


@dataclass(frozen=True)
class RmsScalar(Composite):
    r"""The root mean square $\langle f^2 \rangle^{1/2}$ of a spectral scalar."""

    field_spectral: Expression

    @override
    def expand(self, mesh: Mesh) -> Expression:
        return ParsevalSum(SquaredNormScalar(self.field_spectral)) ** 0.5


@dataclass(frozen=True)
class RmsVector(Composite):
    r"""The root mean square $\langle f_i f_i \rangle^{1/2}$ of a spectral vector."""

    field_spectral: Expression

    @override
    def expand(self, mesh: Mesh) -> Expression:
        return ParsevalSum(SquaredNormVector(self.field_spectral)) ** 0.5


@dataclass(frozen=True)
class RelativeErrorScalar(Composite):
    r"""The relative L2 error $\|f - r\| / \|r\|$ of a spectral scalar field."""

    field_spectral: Expression
    reference_spectral: Expression

    @override
    def expand(self, mesh: Mesh) -> Expression:
        difference_spectral = self.field_spectral - self.reference_spectral
        squares = ParsevalSum(SquaredNormScalar(difference_spectral))
        reference = ParsevalSum(SquaredNormScalar(self.reference_spectral))
        return (squares / reference) ** 0.5


@dataclass(frozen=True)
class RelativeErrorVector(Composite):
    r"""The relative L2 error $\|f - r\| / \|r\|$ of a spectral vector field."""

    field_spectral: Expression
    reference_spectral: Expression

    @override
    def expand(self, mesh: Mesh) -> Expression:
        difference_spectral = self.field_spectral - self.reference_spectral
        squares = ParsevalSum(SquaredNormVector(difference_spectral))
        reference = ParsevalSum(SquaredNormVector(self.reference_spectral))
        return (squares / reference) ** 0.5
