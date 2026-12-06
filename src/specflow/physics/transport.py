"""The advective fluxes of transport by the velocity, at the mesh points.

The divergence of a flux contracts its last component axis, $j$.
"""

from dataclasses import dataclass
from typing import override

from specflow.graph.expressions import Composite, Expression
from specflow.mesh import Mesh
from specflow.numerics.operations import NewComponentAxis, Outer


@dataclass(frozen=True)
class MomentumFlux(Composite):
    """The momentum flux $u_i u_j$, $u_i$ from the first velocity factor."""

    first_physical: Expression
    second_physical: Expression

    @override
    def expand(self, mesh: Mesh) -> Expression:
        return Outer(self.first_physical, self.second_physical)


@dataclass(frozen=True)
class ScalarFlux(Composite):
    r"""The scalar flux $u_j \theta$."""

    scalar_physical: Expression
    velocity_physical: Expression

    @override
    def expand(self, mesh: Mesh) -> Expression:
        return NewComponentAxis(self.scalar_physical) * self.velocity_physical
