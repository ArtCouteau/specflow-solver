"""The interface of an integrator, which owns its time-step controller."""

import math
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping, Sequence

import torch

from specflow.equation import Equation
from specflow.graph.expressions import Expression, Leaf
from specflow.graph.plan import Plan
from specflow.graph.state import State
from specflow.integrators.controllers import TimeStepController
from specflow.mesh import Mesh

LANDING_TOLERANCE = 1e-10

type RunInputs = Callable[
    [Mapping[str, torch.Tensor], float, float], Mapping[str, torch.Tensor]
]


class Integrator(ABC):
    """A time-integration scheme with its time-step controller.

    It owns the leaf of the time step taken, which its step plan reads, and the
    leaf of the proposed time step, which outputs may read; both are 0-D float64
    tensors on the CPU.
    """

    _inputs: RunInputs
    _plan: Plan
    _bounds: Plan | None
    _state: State

    def __init__(self, controller: TimeStepController) -> None:
        self.controller = controller
        self.time_step_taken = Leaf(
            "time_step_taken", torch.tensor(math.nan, dtype=torch.float64)
        )
        self.proposed_time_step = Leaf(
            "proposed_time_step", torch.tensor(math.nan, dtype=torch.float64)
        )

    def setup(
        self,
        mesh: Mesh,
        equations: Sequence[Equation],
        state: State,
        time: float,
        inputs: RunInputs,
        initial_time_step: float | None = None,
    ) -> None:
        """Hold ``state``, at ``time``, and propose the first time step from it."""
        self._state = state
        self._inputs = inputs
        variables = {e.variable: state[e.variable] for e in equations}
        advanced = self.advanced(equations, variables, state.time, self.time_step_taken)
        self._plan = Plan(advanced, mesh, name="step")
        quantities = self.controller.quantities(variables)
        self._bounds = Plan(quantities, mesh, name="bounds") if quantities else None
        self.controller.reset(initial_time_step)
        self.restore(math.nan)
        self._propose(time)

    def step(self, time: float, stop: float) -> tuple[float, float]:
        """Advance the state towards ``stop``, in place, and propose the next step."""
        proposed = self.time_step
        if stop - time <= proposed * (1 + LANDING_TOLERANCE):
            time_step, reached = stop - time, stop
        else:
            time_step, reached = proposed, time + proposed
        self.time_step_taken.tensor.fill_(time_step)
        inputs = self._inputs(self._state.tensors, time, time_step)
        self._state.update(self._plan.evaluate(**inputs), reached)
        self._propose(reached)
        return time_step, reached

    def restore(self, proposed: float) -> None:
        """Hold a proposed time step, such as one a snapshot saved."""
        self.proposed_time_step.tensor.fill_(proposed)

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
        """The state held by ``setup``, which every step updates in place."""
        return self._state

    @property
    def time_step(self) -> float:
        """The time step proposed from the current state."""
        return self.proposed_time_step.tensor.item()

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
        self.restore(self.controller.propose(self._quantities()))
        cfl_number = self.controller.cfl_number
        if cfl_number is not None and not math.isfinite(cfl_number):
            raise FloatingPointError(f"CFL number is not finite at time {time:.6g}")

    def _quantities(self) -> dict[str, float]:
        if self._bounds is None:
            return {}
        values = self._bounds.evaluate()
        return {name: value.max().item() for name, value in values.items()}
