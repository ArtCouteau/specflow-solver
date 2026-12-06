"""The interface of an integrator, which owns its time-step controller.

An integrator builds, once at ``setup``, the plan ``step`` of the state after a step,
from the expressions its scheme returns, and the plan ``bounds`` of the quantities its
controller reads, when it reads any. The bounds plan precedes each proposal and reads
the previous proposal as ``time_step``, NaN before the first. Each step evaluates the
step plan once and replaces the state with its outputs, never modifying a tensor. It
takes the time step its controller proposed from the current state, or is shortened to
land exactly on the stop time when that is within the proposal times one plus
``LANDING_TOLERANCE``. A shortened step is never handed to the controller, so it never
becomes the controller's time step.
"""

import math
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping, Sequence

import torch

from specflow.equation import Equation
from specflow.graph.expressions import Expression, Input
from specflow.graph.inputs import TIME, TIME_STEP, State
from specflow.graph.plan import Plan
from specflow.integrators.controllers import TimeStepController
from specflow.mesh import Mesh

LANDING_TOLERANCE = 1e-10

type RunInputs = Callable[[State, float, float], Mapping[str, torch.Tensor]]


class Integrator(ABC):
    """A time-integration scheme with its time-step controller.

    Args:
        controller: The controller proposing the time step of each step.
    """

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
        """Hold ``state`` and propose the first time step from it.

        Builds the plan ``step`` from ``advanced`` and the plan ``bounds`` of the
        quantities the controller reads, when it reads any, and resets the controller.

        Args:
            mesh: The mesh of the state, given to every plan.
            equations: The equations evolving the state.
            state: The state at ``time``, which every step replaces.
            time: The time of ``state``, at which the first proposal binds the run's
                inputs.
            inputs: The run's inputs at a state, a time and a time step, by name,
                built at each evaluation of a plan.
            initial_time_step: The first time step, in place of the controller's.

        Raises:
            FloatingPointError: The CFL number of the first proposal is not finite.
        """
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
        """Advance the state from ``time`` towards ``stop`` and propose the next step.

        The step plan reads the run's inputs at the current state and ``time``, with
        the time step taken as ``time_step``.

        Returns:
            The time step taken and the time reached: the proposal and ``time`` plus
            it, or ``stop - time`` and ``stop`` when that is within the proposal
            times one plus ``LANDING_TOLERANCE``.

        Raises:
            FloatingPointError: The CFL number of the next proposal is not finite.
        """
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
        """Return the expression of each variable after a step, by name.

        ``equations`` evolve the state, ``state`` holds the expression of each
        variable at the start of the step, by name, and ``time`` and ``time_step``
        those of its time and its time step.
        """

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
