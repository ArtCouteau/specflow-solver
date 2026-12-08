"""The interface of an integrator, which owns its time-step controller."""

import math
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping, Sequence

import torch

from specflow.equation import Equation
from specflow.graph.expressions import Expression, Input, Leaf
from specflow.graph.inputs import TIME, TIME_STEP, State
from specflow.graph.plan import Plan
from specflow.integrators.controllers import TimeStepController
from specflow.mesh import Mesh

LANDING_TOLERANCE = 1e-10

type RunInputs = Callable[[State, float, float], Mapping[str, torch.Tensor]]


class Integrator(ABC):
    """A time-integration scheme with its time-step controller."""

    _inputs: RunInputs
    _plan: Plan
    _bounds: Plan | None

    def __init__(self, controller: TimeStepController) -> None:
        self.controller = controller
        self._state: State = {}
        self._time_step = math.nan

    def setup(
        self,
        mesh: Mesh,
        equations: Sequence[Equation],
        state: State,
        time: float,
        inputs: RunInputs,
        initial_time_step: float | None = None,
    ) -> None:
        """Hold ``state`` and propose the first time step from it."""
        self._state = state
        self._inputs = inputs
        variables = {e.variable: Input(e.variable) for e in equations}
        advanced = self.advanced(equations, variables, Input(TIME), Input(TIME_STEP))
        self._plan = Plan(advanced, mesh, name="step")
        quantities = self.controller.quantities(variables)
        self._bounds = Plan(quantities, mesh, name="bounds") if quantities else None
        self.controller.reset(initial_time_step)
        self._time_step = math.nan
        self._propose(time)

    def step(self, time: float, stop: float) -> tuple[float, float]:
        """Advance the state towards ``stop`` and propose the next step."""
        if stop - time <= self._time_step * (1 + LANDING_TOLERANCE):
            time_step, reached = stop - time, stop
        else:
            time_step, reached = self._time_step, time + self._time_step
        inputs = self._inputs(self._state, time, time_step)
        self._state = self._plan.evaluate(**inputs)
        self._propose(reached)
        return time_step, reached

    @abstractmethod
    def advanced(
        self,
        equations: Sequence[Equation],
        state: Mapping[str, Expression],
        time: Expression,
        time_step: Expression,
    ) -> dict[str, Expression]:
        """Return the expression of each variable after a step, by name."""

    @property
    def state(self) -> State:
        """The current state, which every step replaces."""
        return self._state

    @property
    def time_step(self) -> float:
        """The time step proposed from the current state."""
        return self._time_step

    @property
    def input_names(self) -> frozenset[str]:
        """The names of the inputs the step plan reads, once built by ``setup``."""
        return self._plan.input_names

    @property
    def leaves(self) -> frozenset[Leaf]:
        """The leaves the step plan reads, once built by ``setup``."""
        return self._plan.leaves

    @property
    def cfl_number(self) -> float | None:
        """The controller's CFL number of the last proposal, or None without one."""
        return self.controller.cfl_number

    def _propose(self, time: float) -> None:
        self._time_step = self.controller.propose(self._quantities(time))
        cfl_number = self.controller.cfl_number
        if cfl_number is not None and not math.isfinite(cfl_number):
            raise FloatingPointError(f"CFL number is not finite at time {time:.6g}")

    def _quantities(self, time: float) -> dict[str, float]:
        if self._bounds is None:
            return {}
        values = self._bounds.evaluate(
            **self._inputs(self._state, time, self._time_step)
        )
        return {name: value.max().item() for name, value in values.items()}
