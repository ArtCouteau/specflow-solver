"""Forced HIT with Smagorinsky's closure, at the viscosity of the $N = 128$ DNS."""

import forced_hit
import forced_hit_closure
from specflow.graph.expressions import Expression
from specflow.graph.state import State
from specflow.mesh import Mesh
from specflow.numerics.dealiasing import TwoThirdsProduct
from specflow.numerics.reductions import VolumeAverage
from specflow.numerics.spectral import SphericalMask
from specflow.physics.kinematics import VelocityGradientPhysical
from specflow.physics.rheology import (
    ResidualDissipationPhysical,
    SmagorinskyStressPhysical,
)
from specflow.terms import StressClosure, StressClosureSmagorinsky

DNS_POINTS = 128
COEFFICIENT = 0.17
VISCOSITY_BOUND = 0.05


def dns_viscosity(mesh: Mesh) -> float:
    """Return the molecular viscosity of the forced HIT DNS at $N = 128$."""
    return forced_hit.derived_viscosity(
        Mesh(DNS_POINTS, mesh.length, 3, device=mesh.device)
    )


def width(mesh: Mesh) -> float:
    r"""Return the filter width $\Delta = L / N$."""
    return mesh.length / mesh.points


def closure(mesh: Mesh) -> StressClosure:
    """Return Smagorinsky's closure, filtered by the 2/3 mask."""
    return StressClosureSmagorinsky(
        velocity=forced_hit.VELOCITY,
        coefficient=COEFFICIENT,
        width=width(mesh),
        filter_spectral=SphericalMask(TwoThirdsProduct.radius),
    )


def residual_dissipation_rate(state: State, mesh: Mesh) -> Expression:
    r"""Return the residual dissipation rate $\langle -\tau_{ij} S_{ij} \rangle$."""
    gradient_physical = VelocityGradientPhysical(state[forced_hit.VELOCITY])
    stress_physical = SmagorinskyStressPhysical(
        gradient_physical, COEFFICIENT, width(mesh)
    )
    return VolumeAverage(
        ResidualDissipationPhysical(stress_physical, gradient_physical)
    )


def main() -> None:
    """Run the case, or resume it, then write and log its window statistic."""
    forced_hit_closure.run(
        __doc__ or "",
        "smagorinsky",
        dns_viscosity,
        closure,
        "residual_dissipation_rate",
        residual_dissipation_rate,
        VISCOSITY_BOUND,
    )


if __name__ == "__main__":
    main()
