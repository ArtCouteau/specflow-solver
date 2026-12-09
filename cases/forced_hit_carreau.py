r"""Forced HIT in a Carreau fluid, with $\nu_\infty$ in `Diffusion`.

`Diffusion` carries the infinite-shear viscosity $\nu_\infty$, which IFRK4
integrates exactly, and the closure carries only the excess
$(\nu_0 - \nu_\infty)(1 + (\lambda \dot\gamma)^2)^{(n-1)/2}$, so that the
viscosity of the fluid is their sum.
"""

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
    CarreauStressPhysical,
    ResolvedDissipationPhysical,
)
from specflow.terms import StressClosure, StressClosureCarreau

INFINITE_SHEAR_VISCOSITY = 1 / 1600
ZERO_SHEAR_VISCOSITY = 1 / 100
POWER_INDEX = 0.5
TIME_CONSTANT = 1.0
VISCOSITY_BOUND = 0.02


def infinite_shear_viscosity(mesh: Mesh) -> float:
    """Return the viscosity of `Diffusion`, the infinite-shear viscosity."""
    return INFINITE_SHEAR_VISCOSITY


def closure(mesh: Mesh) -> StressClosure:
    """Return Carreau's closure of the excess viscosity, filtered by the 2/3 mask."""
    return StressClosureCarreau(
        velocity=forced_hit.VELOCITY,
        zero_shear_viscosity=ZERO_SHEAR_VISCOSITY,
        infinite_shear_viscosity=INFINITE_SHEAR_VISCOSITY,
        time_constant=TIME_CONSTANT,
        power_index=POWER_INDEX,
        filter_spectral=SphericalMask(TwoThirdsProduct.radius),
    )


def resolved_dissipation_rate(state: State, mesh: Mesh) -> Expression:
    r"""Return the resolved dissipation rate $\langle \sigma_{ij} S_{ij} \rangle$."""
    gradient_physical = VelocityGradientPhysical(state[forced_hit.VELOCITY])
    stress_physical = CarreauStressPhysical(
        gradient_physical,
        ZERO_SHEAR_VISCOSITY,
        INFINITE_SHEAR_VISCOSITY,
        TIME_CONSTANT,
        POWER_INDEX,
    )
    return VolumeAverage(
        ResolvedDissipationPhysical(stress_physical, gradient_physical)
    )


def main() -> None:
    """Run the case, or resume it, then write and log its window statistic."""
    forced_hit_closure.run(
        __doc__ or "",
        "carreau",
        infinite_shear_viscosity,
        closure,
        "resolved_dissipation_rate",
        resolved_dissipation_rate,
        VISCOSITY_BOUND,
    )


if __name__ == "__main__":
    main()
