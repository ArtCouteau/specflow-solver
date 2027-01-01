import math
from pathlib import Path

import h5py
import pytest
import torch

from fields import make_mesh
from specflow.equation import Equation
from specflow.graph.plan import evaluate
from specflow.graph.state import TIME, State
from specflow.integrators import IFRK4, RK4, Integrator, TimeStepLimiter
from specflow.mesh import Mesh
from specflow.numerics.dealiasing import TwoThirdsRule
from specflow.numerics.spectral import Divergence, Project
from specflow.outputs import Diagnostics, Outputs, gather
from specflow.physics import flows
from specflow.physics.kinematics import CFLRate
from specflow.processing.time_series import TIME_SERIES, read_column
from specflow.request_sets import energetics
from specflow.run_info import RunInfo
from specflow.simulation import Simulation
from specflow.terms import (
    AdvectionDivergenceFormVector,
    Diffusion,
)

VELOCITY = "velocity"
POINTS = 16
LENGTH = 1.0
VISCOSITY = 0.025
CASE_VISCOSITY = 0.01
CASE_POINTS = 32
CASE_END = 1.0
WAVENUMBER_SQUARED = 2
TOLERANCE = 1e-12
ORDER_TOLERANCE = 0.1
FEWEST_ROWS = 10


def exact_spectral(mesh: Mesh, time: float) -> torch.Tensor:
    velocity_physical = flows.taylor_green_2d_physical(mesh, VISCOSITY, time)
    return mesh.decomposition.to_spectral(velocity_physical)


def norm(mesh: Mesh, field_spectral: torch.Tensor) -> float:
    squares = field_spectral.abs().square() * mesh.parseval_weights
    return math.sqrt(mesh.decomposition.sum(squares).sum().item())


def run(
    scheme: type[Integrator], time_step: float, end: float, directory: Path
) -> tuple[float, float]:
    mesh = make_mesh(POINTS, 2, LENGTH)
    terms = [
        Diffusion(VISCOSITY),
        AdvectionDivergenceFormVector(
            TwoThirdsRule, variable=VELOCITY, velocity=VELOCITY
        ),
    ]
    equation = Equation(VELOCITY, terms, projection=Project)
    simulation = Simulation(mesh, [equation], scheme(time_step))

    final = simulation.run(
        {VELOCITY: exact_spectral(mesh, 0.0)}, end, Outputs(directory, RunInfo({}), [])
    )

    expected_spectral = exact_spectral(mesh, end)
    final_spectral = final[VELOCITY]
    error = norm(mesh, final_spectral - expected_spectral)
    divergence_spectral = evaluate(
        Divergence(simulation.state[VELOCITY]), mesh, {VELOCITY: final_spectral}
    )
    divergence = norm(mesh, divergence_spectral)
    return error / norm(mesh, expected_spectral), divergence


def test_ifrk4_is_exact_to_round_off(tmp_path: Path) -> None:
    error, divergence = run(IFRK4, 0.03, 0.8, tmp_path)

    assert error == pytest.approx(0, abs=TOLERANCE)
    assert divergence == pytest.approx(0, abs=TOLERANCE)


def test_rk4_converges_at_fourth_order(tmp_path: Path) -> None:
    coarse, _ = run(RK4, 0.02, 0.6, tmp_path)
    fine, divergence = run(RK4, 0.01, 0.6, tmp_path)

    assert math.log2(coarse / fine) == pytest.approx(4, abs=ORDER_TOLERANCE)
    assert divergence == pytest.approx(0, abs=TOLERANCE)


def test_the_kinetic_energy_rate_is_minus_the_dissipation_rate_at_every_output_time(
    tmp_path: Path,
) -> None:
    mesh = Mesh(CASE_POINTS, 2 * math.pi, 2)
    equation = Equation(
        VELOCITY,
        [
            Diffusion(CASE_VISCOSITY),
            AdvectionDivergenceFormVector(
                TwoThirdsRule, variable=VELOCITY, velocity=VELOCITY
            ),
        ],
        projection=Project,
    )
    arguments = State(mesh, [VELOCITY])
    simulation = Simulation(
        mesh,
        [equation],
        IFRK4(1e-3, [TimeStepLimiter("cfl", CFLRate(arguments[VELOCITY]), 0.5)]),
    )
    state = simulation.state
    tendency = equation.tendency(state, state[TIME])
    velocity = state[VELOCITY]
    series = energetics(mesh, velocity, CASE_VISCOSITY, tendency)
    outputs = Outputs(tmp_path, RunInfo({}), [Diagnostics(series, 0.05)])
    initial = mesh.decomposition.to_spectral(
        flows.taylor_green_2d_physical(mesh, CASE_VISCOSITY, 0.0)
    )

    simulation.run({VELOCITY: initial}, CASE_END, outputs)
    gather(tmp_path, f"{TIME_SERIES}.h5", series)

    with h5py.File(tmp_path / f"{TIME_SERIES}.h5", "r") as file:
        energy, dissipation, rate = (
            read_column(file, name)
            for name in ("kinetic_energy", "dissipation_rate", "kinetic_energy_rate")
        )
    closed_form = -2 * CASE_VISCOSITY * WAVENUMBER_SQUARED * energy
    assert len(rate) > FEWEST_ROWS
    torch.testing.assert_close(rate, closed_form, rtol=TOLERANCE, atol=0)
    torch.testing.assert_close(rate, -dissipation, rtol=TOLERANCE, atol=0)
