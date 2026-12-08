import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import override

import pytest
import torch

from specflow.equation import Equation
from specflow.graph.expressions import Expression, Leaf, Operation
from specflow.graph.plan import evaluate
from specflow.graph.state import State
from specflow.integrators import IFRK4, FixedTimeStep
from specflow.mesh import Mesh
from specflow.numerics.spectral import Curl3D, Divergence, Gradient
from specflow.physics.stochastic import StochasticProcess
from specflow.simulation import Simulation
from specflow.terms import (
    NonlinearTerm,
)

POINTS = 12
LENGTH = 2 * math.pi
TOLERANCE = 1e-12
TIME_STEP = 0.25
SEED = 3


def make_mesh() -> Mesh:
    return Mesh(POINTS, LENGTH, 3)


DERIVATIVES: dict[str, Callable[[Expression], Expression]] = {
    "gradient": Gradient,
    "divergence": Divergence,
    "curl": Curl3D,
}


@pytest.mark.parametrize("derivative", DERIVATIVES.values(), ids=DERIVATIVES.keys())
def test_every_derivative_of_a_nyquist_mode_is_zero(
    derivative: Callable[[Expression], Expression],
) -> None:
    mesh = make_mesh()
    integers = torch.tensor([mesh.points // 2, 0, 0], dtype=mesh.dtype)
    phase = (integers.reshape(3, 1, 1, 1) * mesh.coordinates).sum(0)
    nyquist_physical = torch.cos(2 * math.pi / mesh.length * phase).expand(
        3, -1, -1, -1
    )
    nyquist_spectral = mesh.decomposition.to_spectral(nyquist_physical)

    result = evaluate(derivative(Leaf("velocity", nyquist_spectral)), mesh)

    assert result.abs().max().item() <= TOLERANCE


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


@dataclass(frozen=True)
class CountAtTheMean(Operation):
    """The count of a counter's values on the mean of a spectral scalar, else zero."""

    values: Expression
    scalar_spectral: Expression

    @override
    def compute(
        self, mesh: Mesh, values: torch.Tensor, scalar_spectral: torch.Tensor
    ) -> torch.Tensor:
        contribution = torch.zeros_like(scalar_spectral)
        contribution[..., 0] = values[0]
        return contribution


class Counted(NonlinearTerm):
    """Adds the count of its counter to the mean of the scalar."""

    def __init__(self, counter: Counter) -> None:
        self._counter = counter

    @override
    def contribution(
        self, state: Mapping[str, Expression], time: Expression
    ) -> Expression:
        return CountAtTheMean(self._counter.leaf, state["scalar"])


def test_a_process_is_frozen_over_a_step_and_advanced_once_after_it() -> None:
    readers = 2
    mesh = Mesh(8, LENGTH, 1)
    counter = Counter()
    terms = [Counted(counter) for _ in range(readers)]
    equation = Equation("scalar", terms)
    simulation = Simulation(
        mesh,
        [equation],
        IFRK4(FixedTimeStep(TIME_STEP)),
        stochastic_processes=[counter],
    )
    zeros = torch.zeros(mesh.spectral_shape, dtype=mesh.complex_dtype)

    final = simulation.run(State(mesh, {"scalar": zeros}), 1.0)

    expected_mean = readers * TIME_STEP * (0 + 1 + 2 + 3)
    assert math.isclose(final["scalar"][0].real.item(), expected_mean, rel_tol=1e-15)
    assert torch.equal(counter.values, torch.tensor([4.0, 1.0], dtype=torch.float64))
