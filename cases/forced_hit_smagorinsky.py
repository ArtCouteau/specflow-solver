"""Forced HIT with Smagorinsky's closure, at the viscosity of the $N = 128$ DNS."""

from pathlib import Path

import torch

import forced_hit
import forced_hit_closure
from case import Case
from specflow.graph.expressions import Expression
from specflow.graph.state import State
from specflow.mesh import Mesh
from specflow.numerics.reductions import VolumeAverage
from specflow.numerics.spectral import SphericalMask
from specflow.physics.kinematics import StrainRateTensorPhysical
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
    return forced_hit.derived_viscosity(DNS_POINTS, mesh.length)


def width(mesh: Mesh) -> float:
    r"""Return the filter width $\Delta = L / N$."""
    return mesh.length / mesh.points


def closure(mesh: Mesh) -> StressClosure:
    """Return Smagorinsky's closure, filtered by the band of advection."""
    return StressClosureSmagorinsky(
        velocity=forced_hit.VELOCITY,
        coefficient=COEFFICIENT,
        width=width(mesh),
        filter_spectral=SphericalMask(forced_hit.DEALIASING.radius),
    )


def residual_dissipation_rate(state: State, mesh: Mesh) -> Expression:
    r"""Return the residual dissipation rate $\langle -\tau_{ij} S_{ij} \rangle$."""
    strain_physical = StrainRateTensorPhysical(state[forced_hit.VELOCITY])
    stress_physical = SmagorinskyStressPhysical(
        strain_physical, COEFFICIENT, width(mesh)
    )
    return VolumeAverage(ResidualDissipationPhysical(stress_physical, strain_physical))


SETUP = forced_hit_closure.ClosureSetup(
    name="smagorinsky",
    description=__doc__ or "",
    viscosity=dns_viscosity,
    closure=closure,
    constants={"coefficient": COEFFICIENT},
    dissipation_name="residual_dissipation_rate",
    dissipation=residual_dissipation_rate,
    viscosity_bound=VISCOSITY_BOUND,
)


def build(
    points: int, output: Path, device: torch.device = torch.device("cpu")
) -> Case:
    """Return the case on ``points`` points per side, writing to ``output``."""
    return forced_hit_closure.build(SETUP, points, output, device)


def main() -> None:
    """Run the case, or resume it, then write and log its window statistic."""
    forced_hit_closure.main(SETUP)


if __name__ == "__main__":
    main()
