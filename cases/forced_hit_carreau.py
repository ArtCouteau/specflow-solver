r"""Forced HIT in a Carreau fluid, with $\nu_\infty$ in `Diffusion`.

`Diffusion` carries the infinite-shear viscosity $\nu_\infty$, which IFRK4
integrates exactly, and the closure carries only the excess
$(\nu_0 - \nu_\infty)(1 + (\lambda \dot\gamma)^2)^{(n-1)/2}$, so that the
viscosity of the fluid is their sum.
"""

from pathlib import Path

import torch

import forced_hit
import forced_hit_closure
from case import Case
from specflow.equation import Equation
from specflow.graph import TIME
from specflow.graph.expressions import Expression
from specflow.graph.state import State
from specflow.mesh import Mesh
from specflow.numerics.reductions import VolumeAverage
from specflow.numerics.spectral import SphericalMask
from specflow.physics.kinematics import StrainRateTensorPhysical
from specflow.physics.rheology import (
    CarreauStressPhysical,
    ResolvedDissipationPhysical,
)
from specflow.physics.spectra import (
    BudgetSpectrum,
    MeanViscosityBudgetSpectrum,
    VarianceSpectrum,
)
from specflow.terms import Diffusion, StressClosure, StressClosureCarreau

INFINITE_SHEAR_VISCOSITY = 1 / 1600
ZERO_SHEAR_VISCOSITY = 1 / 100
POWER_INDEX = 0.5
TIME_CONSTANT = 1.0
VISCOSITY_BOUND = 0.02


def infinite_shear_viscosity(mesh: Mesh) -> float:
    """Return the viscosity of `Diffusion`, the infinite-shear viscosity."""
    return INFINITE_SHEAR_VISCOSITY


def closure(mesh: Mesh) -> StressClosure:
    """Return Carreau's closure of the excess viscosity, in the band of advection."""
    return StressClosureCarreau(
        velocity=forced_hit.VELOCITY,
        zero_shear_viscosity=ZERO_SHEAR_VISCOSITY,
        infinite_shear_viscosity=INFINITE_SHEAR_VISCOSITY,
        time_constant=TIME_CONSTANT,
        power_index=POWER_INDEX,
        filter_spectral=SphericalMask(forced_hit.DEALIASING.radius),
    )


def resolved_dissipation_rate(state: State, mesh: Mesh) -> Expression:
    r"""Return the resolved dissipation rate $\langle \sigma_{ij} S_{ij} \rangle$."""
    strain_physical = StrainRateTensorPhysical(state[forced_hit.VELOCITY])
    stress_physical = CarreauStressPhysical(
        strain_physical,
        ZERO_SHEAR_VISCOSITY,
        INFINITE_SHEAR_VISCOSITY,
        TIME_CONSTANT,
        POWER_INDEX,
    )
    return VolumeAverage(ResolvedDissipationPhysical(stress_physical, strain_physical))


def viscous_requests(
    state: State, equation: Equation, diffusion: Diffusion, closure: StressClosure
) -> dict[str, Expression]:
    r"""Return the viscosity variance spectrum and the split of the viscous budget.

    The viscous budget, the closure's plus ``Diffusion``'s, splits into the
    mean-viscosity part, $\langle\nu\rangle = \nu_\infty + \langle \nu_e \rangle$,
    exact under the closure's mask, and the fluctuating-viscosity part.
    """
    velocity = state[forced_hit.VELOCITY]
    viscosity_physical = closure.viscosity_physical(state)
    mean_viscosity = INFINITE_SHEAR_VISCOSITY + VolumeAverage(viscosity_physical)
    closure_budget, diffusion_budget = (
        BudgetSpectrum(velocity, equation.contribution(term, state, state[TIME]))
        for term in (closure, diffusion)
    )
    viscous_budget = closure_budget + diffusion_budget
    mean_budget = MeanViscosityBudgetSpectrum(velocity, mean_viscosity)
    return {
        "viscosity_variance_spectrum": VarianceSpectrum(viscosity_physical),
        "mean_viscosity": mean_viscosity,
        "viscous_budget_spectrum": viscous_budget,
        "mean_viscosity_budget_spectrum": mean_budget,
        "fluctuating_viscosity_budget_spectrum": viscous_budget - mean_budget,
    }


SETUP = forced_hit_closure.ClosureSetup(
    name="carreau",
    description=__doc__ or "",
    viscosity=infinite_shear_viscosity,
    closure=closure,
    constants={
        "zero_shear_viscosity": ZERO_SHEAR_VISCOSITY,
        "infinite_shear_viscosity": INFINITE_SHEAR_VISCOSITY,
        "time_constant": TIME_CONSTANT,
        "power_index": POWER_INDEX,
    },
    dissipation_name="resolved_dissipation_rate",
    dissipation=resolved_dissipation_rate,
    viscosity_bound=VISCOSITY_BOUND,
    viscous_requests=viscous_requests,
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
