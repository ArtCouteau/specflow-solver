"""Energies, dissipation and enstrophy of a spectral velocity, global and local.

Each global diagnostic is a Parseval sum of ``numerics.averages``; it reduces the
component and spatial axes and keeps the leading axes. Each local field is built at the
mesh points, for the moments and histograms of ``numerics.distributions``.
"""

from dataclasses import dataclass
from typing import override

from specflow.graph.expressions import Composite, Expression
from specflow.mesh import Mesh
from specflow.numerics.averages import ParsevalSum
from specflow.numerics.operations import (
    Contraction,
    RemoveMean,
    SquaredNormScalar,
    SquaredNormVector,
    WavenumbersSquared,
)
from specflow.physics.kinematics import (
    StrainRateTensorPhysical,
    VorticitySpectral,
)


@dataclass(frozen=True)
class KineticEnergy(Composite):
    r"""The kinetic energy $\tfrac12 \langle u_i u_i \rangle$."""

    velocity_spectral: Expression

    @override
    def expand(self, mesh: Mesh) -> Expression:
        return 0.5 * ParsevalSum(SquaredNormVector(self.velocity_spectral))


@dataclass(frozen=True)
class FluctuationKineticEnergy(Composite):
    r"""The kinetic energy $\tfrac12 \langle u'_i u'_i \rangle$ of the fluctuation."""

    velocity_spectral: Expression

    @override
    def expand(self, mesh: Mesh) -> Expression:
        return 0.5 * ParsevalSum(RemoveMean(SquaredNormVector(self.velocity_spectral)))


@dataclass(frozen=True)
class DissipationRate(Composite):
    r"""The dissipation rate $\nu \langle \partial_j u_i \partial_j u_i \rangle$.

    It is exactly minus the energy contribution of diffusion,
    $\nu \langle u_i \nabla^2 u_i \rangle$, the Nyquist modes included, and equals
    $2 \nu \langle S_{ij} S_{ij} \rangle$ for a divergence-free velocity whose
    Nyquist modes vanish, since the strain rate leaves them out.
    """

    velocity_spectral: Expression
    viscosity: float

    @override
    def expand(self, mesh: Mesh) -> Expression:
        squares_spectral = (
            SquaredNormVector(self.velocity_spectral) * WavenumbersSquared()
        )
        return self.viscosity * ParsevalSum(squares_spectral)


@dataclass(frozen=True)
class Enstrophy(Composite):
    r"""The enstrophy $\tfrac12 \langle \omega^2 \rangle$, in 2D or 3D."""

    velocity_spectral: Expression

    @override
    def expand(self, mesh: Mesh) -> Expression:
        vorticity_spectral = VorticitySpectral(self.velocity_spectral)
        return 0.5 * ParsevalSum(_squared(mesh, vorticity_spectral))


@dataclass(frozen=True)
class DissipationPhysical(Composite):
    r"""The local dissipation $2 \nu S_{ij} S_{ij}$ at the mesh points."""

    velocity_gradient_physical: Expression
    viscosity: float

    @override
    def expand(self, mesh: Mesh) -> Expression:
        strain_physical = StrainRateTensorPhysical(self.velocity_gradient_physical)
        return 2 * self.viscosity * Contraction(strain_physical, strain_physical)


@dataclass(frozen=True)
class EnstrophyPhysical(Composite):
    r"""The local enstrophy $\tfrac12 \omega^2$ at the mesh points.

    The vorticity is a scalar in 2D and a vector in 3D.
    """

    vorticity_physical: Expression

    @override
    def expand(self, mesh: Mesh) -> Expression:
        return 0.5 * _squared(mesh, self.vorticity_physical)


def _squared(mesh: Mesh, vorticity: Expression) -> Expression:
    if mesh.dimension == 3:
        return SquaredNormVector(vorticity)
    return SquaredNormScalar(vorticity)
