import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import override

import torch

from specflow.equation import Equation
from specflow.graph.expressions import Expression, Capture, Operation
from specflow.graph.plan import evaluate
from specflow.integrators import IFRK4
from specflow.mesh import Mesh
from specflow.numerics.spectral import ToSpectral
from specflow.outputs import Outputs
from specflow.run_info import RunInfo
from specflow.physics.stochastic import StochasticProcess
from specflow.simulation import Simulation
from specflow.terms import (
    NonlinearTerm,
)

POINTS = 12
LENGTH = 2 * math.pi
TIME_STEP = 0.25
SEED = 3


def make_mesh() -> Mesh:
    return Mesh(POINTS, LENGTH, 3)


def test_a_forward_transform_has_no_nyquist_content() -> None:
    mesh = make_mesh()
    generator = torch.Generator().manual_seed(SEED)
    field_physical = torch.randn(
        3, *mesh.physical_shape, generator=generator, dtype=mesh.dtype
    )

    field_spectral = evaluate(ToSpectral(Capture("field", field_physical)), mesh)

    nyquist = (mesh.integer_wavenumbers.abs() == mesh.points // 2).any(dim=0)
    assert torch.count_nonzero(field_spectral[:, nyquist]).item() == 0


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
        return CountAtTheMean(self._counter.capture, state["scalar"])


def test_a_process_is_frozen_over_a_step_and_advanced_once_after_it(
    tmp_path: Path,
) -> None:
    readers = 2
    mesh = Mesh(8, LENGTH, 1)
    counter = Counter()
    terms = [Counted(counter) for _ in range(readers)]
    equation = Equation("scalar", terms)
    simulation = Simulation(mesh, [equation], IFRK4(TIME_STEP))
    zeros = torch.zeros(mesh.spectral_shape, dtype=mesh.complex_dtype)

    outputs = Outputs(tmp_path, 1.0, RunInfo({}))

    simulation.run({"scalar": zeros}, 1.0, outputs)

    final_spectral = outputs.latest_snapshot(mesh).state["scalar"]
    expected_mean = readers * TIME_STEP * (0 + 1 + 2 + 3)
    assert math.isclose(final_spectral[0].real.item(), expected_mean, rel_tol=1e-15)
    assert torch.equal(counter.values, torch.tensor([4.0, 1.0], dtype=torch.float64))
