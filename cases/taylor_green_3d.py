"""The 3D Taylor-Green vortex at Re 1250 without a model, as one script."""

import argparse
import logging
import math
from collections.abc import Mapping
from pathlib import Path

import torch

from specflow.equation import Equation
from specflow.graph.expressions import Expression, total
from specflow.graph.state import TIME
from specflow.integrators import IFRK4, CFLLimiter
from specflow.logs import configure_logging
from specflow.mesh import Mesh
from specflow.numerics.components import Contraction
from specflow.numerics.dealiasing import TwoThirdsRule
from specflow.numerics.elementwise import SquaredNormScalar
from specflow.numerics.reductions import ParsevalSum, VolumeAverage
from specflow.numerics.spectral import Gradient, Project, SphericalMask
from specflow.outputs import Outputs, TimeSeries
from specflow.physics import flows
from specflow.physics.kinematics import StrainRatePhysical, StrainRateTensorPhysical
from specflow.physics.rheology import (
    ResidualDissipationPhysical,
    ResidualStressPhysical,
    SmagorinskyStressPhysical,
)
from specflow.request_sets import (
    Requests,
    derivative_statistics,
    energetics,
    planes,
    scales,
    spectra,
    time_stepping,
)
from specflow.run_info import RunInfo
from specflow.simulation import Simulation
from specflow.terms import AdvectionRotationalFormVector, Diffusion, DiffusiveTerm, Term

VELOCITY = "velocity"
LENGTH = 2 * math.pi
REYNOLDS = 1250
CFL_TARGET = 0.5
INITIAL_TIME_STEP = 1e-3
SNAPSHOT_INTERVAL = 5.0
REQUESTS_INTERVAL = 0.02
PLANES_INTERVAL = 0.1
END = 20.0
A_PRIORI_MESHES = (64, 128)
A_PRIORI_COEFFICIENT = 0.17
A_PRIORI_MOMENTS = (
    "stress_exact_model",
    "stress_exact_exact",
    "stress_model_model",
    "dissipation_exact",
    "dissipation_model",
    "dissipation_exact_exact",
    "dissipation_exact_model",
    "dissipation_model_model",
    "strain_rate_cube",
)

logger = logging.getLogger("specflow.cases." + Path(__file__).stem)


def a_priori_moments(
    velocity: Expression, points: int, les_points: int
) -> dict[str, Expression]:
    """Return the fields averaged for the a priori measures at ``les_points``."""
    mask = SphericalMask(TwoThirdsRule.radius * les_points / points)
    width = LENGTH / les_points
    strain_physical = StrainRateTensorPhysical(velocity * mask)
    exact_physical = ResidualStressPhysical(velocity, mask)
    model_physical = SmagorinskyStressPhysical(
        strain_physical, A_PRIORI_COEFFICIENT, width
    )
    exact_dissipation = ResidualDissipationPhysical(exact_physical, strain_physical)
    model_dissipation = ResidualDissipationPhysical(model_physical, strain_physical)
    strain_rate = StrainRatePhysical(strain_physical)
    fields = (
        Contraction(exact_physical, model_physical),
        Contraction(exact_physical, exact_physical),
        Contraction(model_physical, model_physical),
        exact_dissipation,
        model_dissipation,
        exact_dissipation * exact_dissipation,
        exact_dissipation * model_dissipation,
        model_dissipation * model_dissipation,
        strain_rate**3,
    )
    return dict(zip(A_PRIORI_MOMENTS, fields, strict=True))


def a_priori_requests(velocity: Expression, points: int) -> Requests:
    """Return the volume averages of the a priori moments on each coarser mesh."""
    return {
        f"a_priori_{name}_{les_points}": VolumeAverage(moment)
        for les_points in A_PRIORI_MESHES
        if les_points < points
        for name, moment in a_priori_moments(velocity, points, les_points).items()
    }


def main() -> None:
    """Run the vortex on $N^3$ points, or resume it from its latest snapshot."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("points", type=int, help="the number of points N")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--resume", action="store_true")
    arguments = parser.parse_args()
    points: int = arguments.points
    output: Path = arguments.output or Path(f"taylor_green_3d_{points}")
    configure_logging()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    viscosity = 1 / REYNOLDS
    mesh = Mesh(points, LENGTH, 3, device=device)
    terms: Mapping[str, Term] = {
        "diffusion": Diffusion(viscosity),
        "advection": AdvectionRotationalFormVector(TwoThirdsRule, velocity=VELOCITY),
    }
    equation = Equation(VELOCITY, list(terms.values()), projection=Project)
    integrator = IFRK4(INITIAL_TIME_STEP, [CFLLimiter(VELOCITY, CFL_TARGET)])
    simulation = Simulation(mesh, [equation], integrator)
    state = simulation.state
    velocity = state[VELOCITY]
    contributions = {
        name: equation.contribution(term, state, state[TIME])
        for name, term in terms.items()
    }
    diffusivity = total(
        [
            term.diffusivity(state)
            for term in terms.values()
            if isinstance(term, DiffusiveTerm)
        ]
    )
    series: Requests = {
        **energetics(mesh, velocity, viscosity, equation.tendency(state, state[TIME])),
        **scales(velocity, viscosity, TwoThirdsRule.radius),
        **time_stepping(velocity, diffusivity, integrator.proposed_time_step),
        **spectra(velocity, contributions),
        **derivative_statistics(velocity),
        "velocity_mean_squares": ParsevalSum(SquaredNormScalar(velocity)),
        "velocity_gradient_mean_squares": ParsevalSum(
            SquaredNormScalar(Gradient(velocity))
        ),
        **a_priori_requests(velocity, points),
    }
    outputs = Outputs(
        output,
        SNAPSHOT_INTERVAL,
        RunInfo(
            {
                "equation": {
                    "reynolds_number": REYNOLDS,
                    "dealiasing_radius": TwoThirdsRule.radius,
                },
                "initial_state": {"flow": "taylor_green_3d"},
                "time_stepping": {
                    "integrator": "IFRK4",
                    "cfl_target": CFL_TARGET,
                    "initial_time_step": INITIAL_TIME_STEP,
                },
            }
        ),
        {
            "time_series": TimeSeries(series, REQUESTS_INTERVAL),
            "planes": TimeSeries(planes(velocity, viscosity), PLANES_INTERVAL),
        },
    )
    if arguments.resume:
        simulation.resume(END, outputs)
    else:
        initial = mesh.decomposition.to_spectral(flows.taylor_green_3d_physical(mesh))
        simulation.run({VELOCITY: initial}, END, outputs)
    logger.info(f"finished at t = {END}")


if __name__ == "__main__":
    main()
