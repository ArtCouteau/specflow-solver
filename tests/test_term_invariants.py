import math
from collections.abc import Callable, Mapping, Sequence
from typing import override

import pytest
import torch

from specflow.equation import Equation
from specflow.integrators import IFRK4, FixedTimeStep
from specflow.mesh import Mesh
from specflow.numerics.dealiasing import TwoThirdsDealiasing
from specflow.numerics.decomposition import SerialDecomposition
from specflow.physics.stochastic import StochasticProcess
from specflow.simulation import Simulation
from specflow.terms import (
    AdvectionDivergenceForm,
    Diffusion,
    ForcingOrnsteinUhlenbeck,
    NonlinearTerm,
    State,
)

POINTS = 12
LENGTH = 2 * math.pi
TOLERANCE = 1e-12
TIME_STEP = 0.25
SEED = 3

type Action = Callable[[Mesh, torch.Tensor], object]


def make_mesh() -> Mesh:
    return Mesh(POINTS, LENGTH, 3, SerialDecomposition(POINTS, 3))


def random_velocity_spectral(mesh: Mesh) -> torch.Tensor:
    generator = torch.Generator().manual_seed(0)
    shape = (mesh.dimension, *mesh.physical_shape)
    field_physical = torch.randn(shape, generator=generator, dtype=mesh.dtype)
    return mesh.decomposition.to_spectral(field_physical)


def advection(mesh: Mesh) -> AdvectionDivergenceForm:
    return AdvectionDivergenceForm(mesh, TwoThirdsDealiasing(mesh), "velocity")


def forcing(mesh: Mesh) -> ForcingOrnsteinUhlenbeck:
    return ForcingOrnsteinUhlenbeck(mesh, 0.5, 0.7, 2.0, SEED)


def navier_stokes(mesh: Mesh) -> Equation:
    terms = [
        Diffusion(mesh, "velocity", 0.05, components=(mesh.dimension,)),
        advection(mesh),
        forcing(mesh),
    ]
    return Equation("momentum", "velocity", terms, projection=mesh.project)


def run(mesh: Mesh, velocity_spectral: torch.Tensor) -> object:
    simulation = Simulation(mesh, [navier_stokes(mesh)], IFRK4(FixedTimeStep(0.05)))
    return simulation.run({"velocity": velocity_spectral}, 0.1)


ACTIONS: dict[str, Action] = {
    "gradient": lambda mesh, field: mesh.gradient(field),
    "divergence": lambda mesh, field: mesh.divergence(field),
    "laplacian": lambda mesh, field: mesh.laplacian(field),
    "curl": lambda mesh, field: mesh.curl_3d(field),
    "projection": lambda mesh, field: mesh.project(field),
    "advection": lambda mesh, field: advection(mesh).contribution(
        {"velocity": field}, 0.0
    ),
    "forcing": lambda mesh, field: forcing(mesh).contribution({"velocity": field}, 0.0),
    "run": run,
}

DERIVATIVES: dict[str, Action] = {
    name: ACTIONS[name] for name in ("gradient", "divergence", "curl")
}


@pytest.mark.parametrize("action", ACTIONS.values(), ids=ACTIONS.keys())
def test_no_operator_term_or_run_modifies_its_argument(action: Action) -> None:
    mesh = make_mesh()
    velocity_spectral = random_velocity_spectral(mesh)
    original = velocity_spectral.clone()

    action(mesh, velocity_spectral)

    assert torch.equal(velocity_spectral, original)


@pytest.mark.parametrize("axis", [0, 1, 2])
@pytest.mark.parametrize("derivative", DERIVATIVES.values(), ids=DERIVATIVES.keys())
def test_every_derivative_of_a_nyquist_mode_is_zero(
    derivative: Action, axis: int
) -> None:
    mesh = make_mesh()
    integers = torch.tensor(
        [mesh.points // 2 if a == axis else 0 for a in range(3)], dtype=mesh.dtype
    )
    phase = (integers.reshape(3, 1, 1, 1) * mesh.coordinates).sum(0)
    nyquist_physical = torch.cos(2 * math.pi / mesh.length * phase).expand(
        3, -1, -1, -1
    )
    nyquist_spectral = mesh.decomposition.to_spectral(nyquist_physical)

    result = derivative(mesh, nyquist_spectral)

    assert isinstance(result, torch.Tensor)
    assert result.abs().max().item() <= TOLERANCE


def test_a_field_passed_as_both_factors_is_transformed_once() -> None:
    mesh = make_mesh()
    dealiasing = TwoThirdsDealiasing(mesh)
    field_spectral = random_velocity_spectral(mesh)[0]
    factors_physical: list[torch.Tensor] = []

    def multiply(
        first_physical: torch.Tensor, second_physical: torch.Tensor
    ) -> torch.Tensor:
        factors_physical.extend((first_physical, second_physical))
        return first_physical * second_physical

    square_spectral = dealiasing.product(multiply, field_spectral, field_spectral)

    assert factors_physical[0] is factors_physical[1]
    expected = dealiasing.product(torch.mul, field_spectral, field_spectral.clone())
    torch.testing.assert_close(square_spectral, expected, rtol=0, atol=TOLERANCE)


class Counter(StochasticProcess):
    """Counts its advances in its first value and their time in its second."""

    def __init__(self) -> None:
        super().__init__("counter", 2, torch.float64, SEED)

    @override
    def _draw_initial(self) -> None:
        self.values.zero_()

    @override
    def advance(self, time_step: float) -> None:
        self.values[0] += 1
        self.values[1] += time_step


class Counted(NonlinearTerm):
    """Adds the count of its counter to the mean of the scalar."""

    def __init__(self, counter: Counter, name: str) -> None:
        self._counter = counter
        self._name = name

    @property
    @override
    def name(self) -> str:
        return self._name

    @property
    @override
    def reads(self) -> Mapping[str, tuple[int, ...]]:
        return {"scalar": ()}

    @property
    @override
    def stochastic_processes(self) -> Sequence[StochasticProcess]:
        return (self._counter,)

    @override
    def contribution(self, state: State, time: float) -> torch.Tensor:
        contribution = torch.zeros_like(state["scalar"])
        contribution[..., 0] = self._counter.values[0]
        return contribution


@pytest.mark.parametrize("readers", [1, 2])
def test_a_process_is_frozen_over_a_step_and_advanced_once_after_it(
    readers: int,
) -> None:
    mesh = Mesh(8, LENGTH, 1, SerialDecomposition(8, 1))
    counter = Counter()
    terms = [Counted(counter, f"counted {index}") for index in range(readers)]
    equation = Equation("transport", "scalar", terms)
    simulation = Simulation(mesh, [equation], IFRK4(FixedTimeStep(TIME_STEP)))
    initial = {"scalar": torch.zeros(mesh.spectral_shape, dtype=mesh.complex_dtype)}

    final = simulation.run(initial, 1.0)

    expected_mean = readers * TIME_STEP * (0 + 1 + 2 + 3)
    assert math.isclose(final["scalar"][0].real.item(), expected_mean, rel_tol=1e-15)
    assert torch.equal(counter.values, torch.tensor([4.0, 1.0], dtype=torch.float64))


def test_the_forcing_is_frozen_over_the_stages_of_a_step() -> None:
    term = forcing(make_mesh())

    first = term.contribution({}, 0.0).clone()
    again = term.contribution({}, 0.3).clone()
    (process,) = term.stochastic_processes
    process.advance(0.1)
    advanced = term.contribution({}, 0.3)

    assert torch.equal(again, first)
    assert not torch.equal(advanced, first)
