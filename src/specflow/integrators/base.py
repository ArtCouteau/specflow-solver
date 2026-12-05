"""The interface of an integrator, which owns its time-step controller.

An integrator binds a state at ``setup`` and advances its tensors in place. Each step
takes the time step its controller proposed from the current state, or is shortened
to land exactly on the stop time when that is within the proposal times one plus
``LANDING_TOLERANCE``. A shortened step is never handed to the controller, so it
never becomes the controller's time step.
"""

import math
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping, Sequence

import torch

from specflow.equation import Equation
from specflow.expressions import Input, Plan
from specflow.integrators.controllers import TimeStepController
from specflow.mesh import Mesh
from specflow.terms import State

LANDING_TOLERANCE = 1e-10

type RunInputs = Callable[[State, float, float], Mapping[str, torch.Tensor]]


class Integrator(ABC):
    """A time-integration scheme with its time-step controller.

    Args:
        controller: The controller proposing the time step of each step.
    """

    _inputs: RunInputs
    _bounds: Plan | None

    def __init__(self, controller: TimeStepController) -> None:
        self.controller = controller
        self._time_step = math.nan
        self._step = 0

    @abstractmethod
    def setup(
        self,
        mesh: Mesh,
        equations: Sequence[Equation],
        state: dict[str, torch.Tensor],
        inputs: RunInputs,
        initial_time_step: float | None = None,
        *,
        time: float = 0.0,
        step: int = 0,
    ) -> None:
        """Bind ``state`` and propose the first time step from it.

        Builds the plans of the equations, and the plan ``bounds`` of the quantities
        the controller reads when it reads any, allocates the stage buffers once, and
        resets the controller.

        Args:
            mesh: The mesh of the state, given to every plan.
            equations: The equations evolving the state.
            state: The state whose tensors every step advances in place.
            inputs: The run's inputs at a state, a time and a time step, by name,
                built at each evaluation of a plan.
            initial_time_step: The first time step, in place of the controller's.
            time: The time of ``state``, which an error message names.
            step: The index of the step reaching ``state``, which an error message
                names.

        Raises:
            FloatingPointError: The CFL number of the first proposal is not finite.
        """

    @abstractmethod
    def step(self, time: float, stop: float) -> float:
        """Advance the state from ``time`` towards ``stop`` and propose the next step.

        Returns:
            The time step taken: the proposal, or ``stop - time`` when that is
            within the proposal times one plus ``LANDING_TOLERANCE``.

        Raises:
            FloatingPointError: The CFL number of the next proposal is not finite.
        """

    @property
    def time_step(self) -> float:
        """The time step proposed from the current state."""
        return self._time_step

    @property
    def cfl_number(self) -> float | None:
        """The controller's CFL number of the last proposal, or None without one."""
        return self.controller.cfl_number

    def _start(
        self,
        mesh: Mesh,
        state: State,
        inputs: RunInputs,
        initial_time_step: float | None,
        time: float,
        step: int,
    ) -> None:
        self._inputs = inputs
        quantities = self.controller.quantities({v: Input(v) for v in state})
        self._bounds = Plan(quantities, mesh, name="bounds") if quantities else None
        self.controller.reset(initial_time_step)
        self._step = step
        self._propose(state, time)

    def _landing(self, time: float, stop: float) -> tuple[float, float]:
        if stop - time <= self._time_step * (1 + LANDING_TOLERANCE):
            return stop - time, stop
        return self._time_step, time + self._time_step

    def _finish(self, state: State, time: float) -> None:
        self._step += 1
        self._propose(state, time)

    def _propose(self, state: State, time: float) -> None:
        self._time_step = self.controller.propose(self._quantities(state, time))
        cfl_number = self.controller.cfl_number
        if cfl_number is not None and not math.isfinite(cfl_number):
            raise FloatingPointError(
                f"CFL number is not finite at step {self._step}, time {time:.6g}"
            )

    def _quantities(self, state: State, time: float) -> dict[str, float]:
        if self._bounds is None:
            return {}
        values = self._bounds.evaluate(**self._inputs(state, time, self._time_step))
        return {name: value.item() for name, value in values.items()}
