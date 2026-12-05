"""The advective fluxes of transport by the velocity, at the mesh points.

The divergence of a flux contracts its last component axis, $j$.
"""

from dataclasses import dataclass
from typing import override

import torch

from specflow.expressions import Composite, Expression
from specflow.mesh import Mesh
from specflow.numerics import algebra
from specflow.numerics.operations import NewComponentAxis, Outer


def momentum_flux(
    mesh: Mesh, first_physical: torch.Tensor, second_physical: torch.Tensor
) -> torch.Tensor:
    """Return the momentum flux $u_i u_j$, $u_i$ from the first velocity factor."""
    return algebra.outer(first_physical, second_physical, mesh.dimension)


def scalar_flux(
    mesh: Mesh, scalar_physical: torch.Tensor, velocity_physical: torch.Tensor
) -> torch.Tensor:
    r"""Return the scalar flux $u_j \theta$."""
    component_axis = -mesh.dimension - 1
    return scalar_physical.unsqueeze(component_axis) * velocity_physical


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
