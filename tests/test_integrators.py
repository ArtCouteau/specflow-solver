import math
from collections.abc import Mapping, Sequence
from typing import override

import pytest
import torch

from specflow import flows
from specflow.decomposition import SerialDecomposition
from specflow.equation import Equation
from specflow.integrators import (
    IFRK4,
    LANDING_TOLERANCE,
    RK4,
    CFLTimeStep,
    FixedTimeStep,
    Integrator,
)
from specflow.mesh import Mesh
from specflow.simulation import Simulation
from specflow.stochastic import StochasticProcess
from specflow.terms import Diffusion, NonlinearTerm, State

POINTS = 16
DIFFUSIVITY = 0.5
FREQUENCY = 3.0
AMPLITUDES = {1: 1.0, 2: -0.5, 3: 0.25}
MEAN_FLOW = (0.5, 0.25)
TARGET = 0.45
INITIAL = 1e-3


class Rotation(NonlinearTerm):
    @property
    @override
    def name(self) -> str:
        return "rotation"

    @property
    @override
    def reads(self) -> Mapping[str, tuple[int, ...]]:
        return {"scalar": ()}

    @property
    @override
    def stochastic_processes(self) -> Sequence[StochasticProcess]:
        return ()

    @override
    def contribution(self, state: State, time: float) -> torch.Tensor:
        return state["scalar"] * (1j * FREQUENCY)


class BlowingUp(NonlinearTerm):
    def __init__(self, after: float) -> None:
        self.after = after

    @property
    @override
    def name(self) -> str:
        return "blowing up"

    @property
    @override
    def reads(self) -> Mapping[str, tuple[int, ...]]:
        return {"velocity": (2,)}

    @property
    @override
    def stochastic_processes(self) -> Sequence[StochasticProcess]:
        return ()

    @override
    def contribution(self, state: State, time: float) -> torch.Tensor:
        value = math.nan if time > self.after else 0.0
        return torch.full_like(state["velocity"], value)


def norm(field_spectral: torch.Tensor) -> float:
    return field_spectral.abs().square().sum().sqrt().item()


def scalar_mesh() -> Mesh:
    return Mesh(POINTS, 2 * math.pi, 1, SerialDecomposition(POINTS, 1))


def transport(mesh: Mesh) -> Equation:
    terms = [Diffusion(mesh, "scalar", DIFFUSIVITY), Rotation()]
    return Equation("transport", "scalar", terms)


def scalar_state(mesh: Mesh) -> dict[str, torch.Tensor]:
    initial_physical = flows.diffusion_1d_physical(mesh, AMPLITUDES, DIFFUSIVITY, 0.0)
    return {"scalar": mesh.decomposition.to_spectral(initial_physical)}


def exact_scalar(
    mesh: Mesh, initial_spectral: torch.Tensor, time: float
) -> torch.Tensor:
    growth = (-DIFFUSIVITY * mesh.wavenumbers_squared + 1j * FREQUENCY) * time
    return initial_spectral * growth.exp()


def relative_error(scheme: type[RK4], time_step: float) -> float:
    mesh = scalar_mesh()
    integrator = scheme(FixedTimeStep(time_step))
    simulation = Simulation(mesh, [transport(mesh)], integrator)
    initial = scalar_state(mesh)
    end = 0.8

    final = simulation.run(initial, end)

    expected_spectral = exact_scalar(mesh, initial["scalar"], end)
    return norm(final["scalar"] - expected_spectral) / norm(expected_spectral)


@pytest.mark.parametrize("scheme", [RK4, IFRK4], ids=["RK4", "IFRK4"])
def test_a_nonlinear_term_converges_at_fourth_order(scheme: type[RK4]) -> None:
    coarse = relative_error(scheme, 0.02)
    fine = relative_error(scheme, 0.01)

    assert abs(math.log2(coarse / fine) - 4) <= 0.1


def test_ifrk4_is_a_kind_of_rk4() -> None:
    assert issubclass(IFRK4, RK4)
    assert issubclass(RK4, Integrator)


@pytest.mark.parametrize("scheme", [RK4, IFRK4], ids=["RK4", "IFRK4"])
def test_a_step_lands_on_its_stop_time(scheme: type[RK4]) -> None:
    mesh = scalar_mesh()
    integrator = scheme(FixedTimeStep(0.03))
    initial = scalar_state(mesh)
    state = {"scalar": initial["scalar"].clone()}
    integrator.setup([transport(mesh)], state)

    taken = [integrator.step(0.0, 0.05), integrator.step(0.03, 0.05)]

    assert taken == [0.03, 0.05 - 0.03]
    assert integrator.time_step == 0.03
    expected_spectral = exact_scalar(mesh, initial["scalar"], 0.05)
    assert norm(state["scalar"] - expected_spectral) <= 1e-6 * norm(expected_spectral)


def test_a_stop_within_the_landing_tolerance_is_reached_in_one_step() -> None:
    mesh = scalar_mesh()
    integrator = IFRK4(FixedTimeStep(0.03))
    integrator.setup([transport(mesh)], scalar_state(mesh))
    stop = 0.1 + 0.03 * (1 + LANDING_TOLERANCE / 2)

    taken = integrator.step(0.1, stop)

    assert taken == stop - 0.1


def velocity_mesh() -> Mesh:
    return Mesh(POINTS, 1.0, 2, SerialDecomposition(POINTS, 2))


def uniform_flow(mesh: Mesh) -> dict[str, torch.Tensor]:
    velocity_physical = torch.tensor(MEAN_FLOW, dtype=mesh.dtype).reshape(2, 1, 1)
    velocity_physical = velocity_physical.expand(2, *mesh.physical_shape)
    return {"velocity": mesh.decomposition.to_spectral(velocity_physical)}


def mean_flow_speed(mesh: Mesh) -> float:
    return sum(abs(component) for component in MEAN_FLOW) / mesh.spacing


def still_momentum() -> Equation:
    return Equation("momentum", "velocity", [BlowingUp(after=math.inf)])


def test_a_shortened_step_never_becomes_the_controllers_time_step() -> None:
    mesh = velocity_mesh()
    integrator = IFRK4(CFLTimeStep(mesh, "velocity", TARGET, INITIAL))
    integrator.setup([still_momentum()], uniform_flow(mesh))

    taken = integrator.step(0.0, INITIAL / 2)

    assert taken == INITIAL / 2
    assert integrator.time_step == INITIAL * 1.2
    cfl_number = integrator.cfl_number
    assert cfl_number is not None
    expected = INITIAL * 1.2 * mean_flow_speed(mesh)
    assert math.isclose(cfl_number, expected, rel_tol=1e-12)


def test_setup_starts_from_the_given_initial_time_step() -> None:
    mesh = velocity_mesh()
    integrator = RK4(CFLTimeStep(mesh, "velocity", TARGET, INITIAL))

    integrator.setup([still_momentum()], uniform_flow(mesh), 2 * INITIAL)

    assert integrator.time_step == 2 * INITIAL


def test_a_fixed_time_step_has_no_cfl_number() -> None:
    mesh = scalar_mesh()
    integrator = RK4(FixedTimeStep(0.03))

    integrator.setup([transport(mesh)], scalar_state(mesh))

    assert integrator.cfl_number is None


def test_a_non_finite_cfl_number_raises_with_its_step_and_time() -> None:
    mesh = velocity_mesh()
    time_step = TARGET / mean_flow_speed(mesh)
    equation = Equation("momentum", "velocity", [BlowingUp(after=time_step)])
    integrator = IFRK4(CFLTimeStep(mesh, "velocity", TARGET, time_step))
    integrator.setup([equation], uniform_flow(mesh))
    integrator.step(0.0, 1.0)

    with pytest.raises(FloatingPointError, match="CFL number.*step 2, time 0.075"):
        integrator.step(time_step, 1.0)
