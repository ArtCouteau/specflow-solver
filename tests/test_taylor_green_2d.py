import math
from pathlib import Path

import h5py
import torch

from specflow.equation import Equation
from specflow.graph.state import TIME
from specflow.integrators import IFRK4, RK4, CFLLimiter, Integrator
from specflow.mesh import Mesh
from specflow.numerics.dealiasing import TwoThirdsRule
from specflow.graph.plan import evaluate
from specflow.numerics.spectral import Divergence, Project
from specflow.outputs import Outputs, TimeSeries
from specflow.processing.time_series import TIME_SERIES, read_column
from specflow.physics.energetics import (
    DissipationRate,
    KineticEnergy,
    KineticEnergyRate,
)
from specflow.run_info import RunInfo
from specflow.physics import flows
from specflow.simulation import Simulation
from specflow.terms import (
    AdvectionDivergenceFormVector,
    AdvectionRotationalFormVector,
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


def make_mesh() -> Mesh:
    return Mesh(POINTS, LENGTH, 2)


def exact_spectral(mesh: Mesh, time: float) -> torch.Tensor:
    velocity_physical = flows.taylor_green_2d_physical(mesh, VISCOSITY, time)
    return mesh.decomposition.to_spectral(velocity_physical)


def norm(mesh: Mesh, field_spectral: torch.Tensor) -> float:
    squares = field_spectral.abs().square() * mesh.parseval_weights
    return math.sqrt(mesh.decomposition.sum(squares).sum().item())


def run(
    scheme: type[Integrator], time_step: float, end: float, directory: Path
) -> tuple[float, float]:
    mesh = make_mesh()
    terms = [
        Diffusion(VISCOSITY),
        AdvectionDivergenceFormVector(
            TwoThirdsRule, variable=VELOCITY, velocity=VELOCITY
        ),
    ]
    equation = Equation(VELOCITY, terms, projection=Project)
    simulation = Simulation(mesh, [equation], scheme(time_step))
    outputs = Outputs(directory, end, RunInfo({}))

    simulation.run({VELOCITY: exact_spectral(mesh, 0.0)}, end, outputs)

    expected_spectral = exact_spectral(mesh, end)
    final_spectral = outputs.latest_snapshot(mesh).state[VELOCITY]
    error = norm(mesh, final_spectral - expected_spectral)
    divergence_spectral = evaluate(
        Divergence(simulation.state[VELOCITY]), mesh, {VELOCITY: final_spectral}
    )
    divergence = norm(mesh, divergence_spectral)
    return error / norm(mesh, expected_spectral), divergence


def test_ifrk4_is_exact_to_round_off(tmp_path: Path) -> None:
    error, divergence = run(IFRK4, 0.03, 0.8, tmp_path)

    assert error <= 1e-12
    assert divergence <= 1e-12


def test_rk4_converges_at_fourth_order(tmp_path: Path) -> None:
    coarse, _ = run(RK4, 0.02, 0.6, tmp_path / "coarse")
    fine, divergence = run(RK4, 0.01, 0.6, tmp_path / "fine")

    assert abs(math.log2(coarse / fine) - 4) <= 0.1
    assert divergence <= 1e-12


def test_the_kinetic_energy_rate_is_minus_the_dissipation_rate_at_every_output_time(
    tmp_path: Path,
) -> None:
    mesh = Mesh(CASE_POINTS, 2 * math.pi, 2)
    equation = Equation(
        VELOCITY,
        [
            Diffusion(CASE_VISCOSITY),
            AdvectionRotationalFormVector(TwoThirdsRule, velocity=VELOCITY),
        ],
        projection=Project,
    )
    simulation = Simulation(mesh, [equation], IFRK4(1e-3, [CFLLimiter(VELOCITY, 0.5)]))
    state = simulation.state
    tendency = equation.tendency(state, state[TIME])
    velocity = state[VELOCITY]
    series = {
        "energy": KineticEnergy(velocity),
        "dissipation_rate": DissipationRate(velocity, CASE_VISCOSITY),
        "kinetic_energy_rate": KineticEnergyRate(velocity, tendency),
    }
    outputs = Outputs(
        tmp_path, CASE_END, RunInfo({}), {TIME_SERIES: TimeSeries(series, 0.05)}
    )
    initial = mesh.decomposition.to_spectral(
        flows.taylor_green_2d_physical(mesh, CASE_VISCOSITY, 0.0)
    )

    simulation.run({VELOCITY: initial}, CASE_END, outputs)

    with h5py.File(tmp_path / f"{TIME_SERIES}.h5", "r") as file:
        energy, dissipation, rate = (
            read_column(file, name)
            for name in ("energy", "dissipation_rate", "kinetic_energy_rate")
        )
    closed_form = -2 * CASE_VISCOSITY * WAVENUMBER_SQUARED * energy
    assert len(rate) > 10
    torch.testing.assert_close(rate, closed_form, rtol=1e-12, atol=0)
    torch.testing.assert_close(rate, -dissipation, rtol=1e-12, atol=0)
