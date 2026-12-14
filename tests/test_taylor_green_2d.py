import dataclasses
import gc
import math
import weakref
from collections.abc import Mapping
from pathlib import Path

import h5py
import torch

import taylor_green_2d
from specflow.equation import Equation
from specflow.integrators import IFRK4, RK4, Integrator
from specflow.mesh import Mesh
from specflow.numerics.dealiasing import TwoThirdsRule
from specflow.graph.plan import evaluate
from specflow.numerics.spectral import Divergence, Project
from specflow.outputs import Outputs
from specflow.physics import flows
from specflow.simulation import Simulation
from specflow.terms import AdvectionDivergenceFormVector, Diffusion

VELOCITY = "velocity"
POINTS = 16
LENGTH = 1.0
VISCOSITY = 0.025
CASE_VISCOSITY = 0.01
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
    outputs = Outputs(directory, end)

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


def read_dataset(file: h5py.File, name: str) -> torch.Tensor:
    dataset = file[name]
    assert isinstance(dataset, h5py.Dataset)
    return torch.as_tensor(dataset[()])


def test_the_kinetic_energy_rate_is_minus_the_dissipation_rate_at_every_output_time(
    tmp_path: Path,
) -> None:
    taylor_green_2d.build(tmp_path).run()

    with h5py.File(tmp_path / "time_series.h5", "r") as series:
        energy = read_dataset(series, "kinetic_energy")
        dissipation = read_dataset(series, "dissipation_rate")
        rate = read_dataset(series, "kinetic_energy_rate")
    closed_form = -2 * CASE_VISCOSITY * WAVENUMBER_SQUARED * energy
    assert len(rate) > 10
    torch.testing.assert_close(rate, closed_form, rtol=1e-12, atol=0)
    torch.testing.assert_close(rate, -dissipation, rtol=1e-12, atol=0)


def test_a_run_holds_no_initial_velocity_after_its_first_step(
    tmp_path: Path,
) -> None:
    case = taylor_green_2d.build(tmp_path)
    built = case.initial
    given: list[weakref.ref[torch.Tensor]] = []
    started: list[weakref.ref[torch.Tensor]] = []
    held_at_steps: list[bool] = []
    step = case.simulation.integrator.step

    def spy_initial() -> dict[str, torch.Tensor]:
        initial = built()
        given.append(weakref.ref(initial[VELOCITY]))
        return initial

    def spy_step(
        values: Mapping[str, torch.Tensor], time_step: float, time: float
    ) -> dict[str, torch.Tensor]:
        if not started:
            started.append(weakref.ref(values[VELOCITY]))
        gc.collect()
        held_at_steps.append(given[0]() is not None or started[0]() is not None)
        return step(values, time_step, time)

    case.simulation.integrator.step = spy_step
    dataclasses.replace(case, initial=spy_initial).run()

    assert held_at_steps[0] is True
    assert held_at_steps[1] is False
