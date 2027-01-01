"""Energies, dissipation and enstrophy of a spectral velocity, global and local."""

from dataclasses import dataclass
from typing import override

from specflow.graph.expressions import Composite, Expression
from specflow.graph.requests import Coordinate, Diagnostic
from specflow.mesh import Mesh
from specflow.numerics.components import (
    Contraction,
    Outer,
    RealInner,
    SquaredNormVector,
    SymmetricComponents,
    symmetric_coordinate,
)
from specflow.numerics.elementwise import Conjugate, RealPart, SquaredNormScalar
from specflow.numerics.geometry import WavenumbersSquared
from specflow.numerics.reductions import ParsevalSum
from specflow.numerics.spectral import RemoveMean
from specflow.physics.kinematics import (
    VorticitySpectral,
)


@dataclass(frozen=True)
class KineticEnergy(Diagnostic):
    r"""The kinetic energy $E = \tfrac12 \langle u_i u_i \rangle$."""

    velocity_spectral: Expression

    @override
    def expand(self, mesh: Mesh) -> Expression:
        return 0.5 * ParsevalSum(SquaredNormVector(self.velocity_spectral))

    @override
    def label(self) -> str:
        return "$E$"

    @override
    def coordinates(self, mesh: Mesh) -> tuple[Coordinate, ...]:
        return ()


@dataclass(frozen=True)
class KineticEnergyRate(Diagnostic):
    r"""The rate $\partial_t E$ of the kinetic energy.

    The tendency $\hat r_i$ is the equation's whole tendency, as it stands.
    """

    velocity_spectral: Expression
    tendency_spectral: Expression

    @override
    def expand(self, mesh: Mesh) -> Expression:
        return ParsevalSum(RealInner(self.velocity_spectral, self.tendency_spectral))

    @override
    def label(self) -> str:
        return r"$\partial_t E$"

    @override
    def coordinates(self, mesh: Mesh) -> tuple[Coordinate, ...]:
        return ()


@dataclass(frozen=True)
class EnstrophyRate(Diagnostic):
    r"""The rate of the enstrophy $\tfrac12 \langle \omega^2 \rangle$ of the tendency.

    The $\kappa^2$-weighted twin of ``KineticEnergyRate``.
    """

    velocity_spectral: Expression
    tendency_spectral: Expression

    @override
    def expand(self, mesh: Mesh) -> Expression:
        density_spectral = RealInner(self.velocity_spectral, self.tendency_spectral)
        return ParsevalSum(density_spectral * WavenumbersSquared())

    @override
    def label(self) -> str:
        return r"$\partial_t \Omega$"

    @override
    def coordinates(self, mesh: Mesh) -> tuple[Coordinate, ...]:
        return ()


@dataclass(frozen=True)
class FluctuationKineticEnergy(Diagnostic):
    r"""The kinetic energy $\tfrac12 \langle u'_i u'_i \rangle$ of the fluctuation."""

    velocity_spectral: Expression

    @override
    def expand(self, mesh: Mesh) -> Expression:
        return 0.5 * ParsevalSum(RemoveMean(SquaredNormVector(self.velocity_spectral)))

    @override
    def label(self) -> str:
        return r"$k$"

    @override
    def coordinates(self, mesh: Mesh) -> tuple[Coordinate, ...]:
        return ()


@dataclass(frozen=True)
class ReynoldsStress(Diagnostic):
    r"""The Reynolds stresses $\langle u'_i u'_j \rangle$ at the ``symmetric_pairs``."""

    velocity_spectral: Expression

    @override
    def expand(self, mesh: Mesh) -> Expression:
        product_spectral = Outer(
            Conjugate(self.velocity_spectral), self.velocity_spectral
        )
        pairs_spectral = SymmetricComponents(product_spectral)
        return ParsevalSum(RemoveMean(RealPart(pairs_spectral)))

    @override
    def label(self) -> str:
        return r"$\langle u'_i u'_j \rangle$"

    @override
    def coordinates(self, mesh: Mesh) -> tuple[Coordinate, ...]:
        return (symmetric_coordinate(mesh.dimension),)


@dataclass(frozen=True)
class DissipationRate(Diagnostic):
    r"""The dissipation rate $\nu \langle \partial_j u_i \partial_j u_i \rangle$."""

    velocity_spectral: Expression
    viscosity: float

    @override
    def expand(self, mesh: Mesh) -> Expression:
        squared_norm_spectral = SquaredNormVector(self.velocity_spectral)
        squares_spectral = squared_norm_spectral * WavenumbersSquared()
        return self.viscosity * ParsevalSum(squares_spectral)

    @override
    def label(self) -> str:
        return r"$\varepsilon$"

    @override
    def coordinates(self, mesh: Mesh) -> tuple[Coordinate, ...]:
        return ()


@dataclass(frozen=True)
class Enstrophy(Diagnostic):
    r"""The enstrophy $\tfrac12 \langle \omega^2 \rangle$, in 2D or 3D."""

    velocity_spectral: Expression

    @override
    def expand(self, mesh: Mesh) -> Expression:
        vorticity_spectral = VorticitySpectral(self.velocity_spectral)
        return 0.5 * ParsevalSum(_squared(mesh, vorticity_spectral))

    @override
    def label(self) -> str:
        return r"$\Omega$"

    @override
    def coordinates(self, mesh: Mesh) -> tuple[Coordinate, ...]:
        return ()


@dataclass(frozen=True)
class Helicity(Diagnostic):
    r"""The helicity $\tfrac12 \langle u_i \omega_i \rangle$, in 3D."""

    velocity_spectral: Expression

    @override
    def expand(self, mesh: Mesh) -> Expression:
        vorticity_spectral = VorticitySpectral(self.velocity_spectral)
        density_spectral = RealInner(self.velocity_spectral, vorticity_spectral)
        return 0.5 * ParsevalSum(density_spectral)

    @override
    def label(self) -> str:
        return r"$H$"

    @override
    def coordinates(self, mesh: Mesh) -> tuple[Coordinate, ...]:
        return ()


@dataclass(frozen=True)
class DissipationPhysical(Composite):
    r"""The local dissipation $2 \nu S_{ij} S_{ij}$ at the mesh points."""

    strain_rate_tensor_physical: Expression
    viscosity: float

    @override
    def expand(self, mesh: Mesh) -> Expression:
        strain_physical = self.strain_rate_tensor_physical
        return 2 * self.viscosity * Contraction(strain_physical, strain_physical)


@dataclass(frozen=True)
class EnstrophyPhysical(Composite):
    r"""The local enstrophy $\tfrac12 \omega^2$ at the mesh points."""

    vorticity_physical: Expression

    @override
    def expand(self, mesh: Mesh) -> Expression:
        return 0.5 * _squared(mesh, self.vorticity_physical)


def _squared(mesh: Mesh, vorticity: Expression) -> Expression:
    if mesh.dimension == 3:
        return SquaredNormVector(vorticity)
    return SquaredNormScalar(vorticity)
