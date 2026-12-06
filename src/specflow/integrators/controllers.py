"""Time-step controllers, which propose the time step of each step of an integrator.

The integrator shortens a step to land exactly on a stop time; a shortened step
never reaches the controller, so it never becomes the controller's time step.
"""

import math
from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass
from typing import override

from specflow.graph.expressions import Expression
from specflow.mesh import Mesh
from specflow.numerics.averages import Maximum
from specflow.numerics.operations import Absolute, ComponentSum, ToPhysical


class TimeStepController(ABC):
    """The interface every time-step controller provides to an integrator."""

    @abstractmethod
    def reset(self, initial: float | None = None) -> None:
        """Forget earlier proposals, so that the next one is a run's first.

        Args:
            initial: The first time step of the run, for a controller that takes
                one, in place of its own.
        """

    @abstractmethod
    def quantities(self, state: Mapping[str, Expression]) -> dict[str, Expression]:
        """Return the expressions the proposals read, by name.

        ``state`` holds the expression of each variable, by name.
        """

    @abstractmethod
    def propose(self, quantities: Mapping[str, float]) -> float:
        """Return the time step of the next step.

        ``quantities`` holds the value at the current state of each expression that
        ``quantities`` returns, by name, the largest over any leading axes.
        """

    @property
    @abstractmethod
    def cfl_number(self) -> float | None:
        """The CFL number of the last proposal at its state, or None without one."""


@dataclass(frozen=True)
class FixedTimeStep(TimeStepController):
    """A prescribed, constant time step."""

    value: float

    def __post_init__(self) -> None:
        if not (math.isfinite(self.value) and self.value > 0):
            raise ValueError(f"time step must be positive and finite, got {self.value}")

    @override
    def reset(self, initial: float | None = None) -> None:
        pass

    @override
    def quantities(self, state: Mapping[str, Expression]) -> dict[str, Expression]:
        return {}

    @override
    def propose(self, quantities: Mapping[str, float]) -> float:
        return self.value

    @property
    @override
    def cfl_number(self) -> None:
        return None


class CFLTimeStep(TimeStepController):
    r"""A time step adapted to a target CFL number.

    The CFL number is $C = \Delta t \max \sum_i |u_i| / \Delta x$. The first
    proposal of every run is ``initial``, or the time step given to ``reset``, so a
    run resumed from a snapshot with its stored time step proposes what the
    uninterrupted run proposed. Each later proposal multiplies the previous one by
    ``target`` over its CFL number at the current state, capped at ``max_growth``.

    Args:
        mesh: The mesh of the velocity.
        variable: The state key of the velocity.
        target: The CFL number aimed at.
        initial: The first time step of every run that ``reset`` gives none.
        max_growth: The largest ratio between two successive time steps.
    """

    def __init__(
        self,
        mesh: Mesh,
        variable: str,
        target: float,
        initial: float,
        max_growth: float = 1.2,
    ) -> None:
        _check_positive("target", target)
        _check_positive("initial time step", initial)
        if not (math.isfinite(max_growth) and max_growth >= 1):
            raise ValueError(
                f"max growth must be finite and at least 1, got {max_growth}"
            )
        self.mesh = mesh
        self.variable = variable
        self.target = target
        self.initial = initial
        self.max_growth = max_growth
        self._time_step = initial
        self._cfl_number: float | None = None

    @property
    @override
    def cfl_number(self) -> float | None:
        return self._cfl_number

    @override
    def reset(self, initial: float | None = None) -> None:
        if initial is not None:
            _check_positive("initial time step", initial)
        self._time_step = self.initial if initial is None else initial
        self._cfl_number = None

    @override
    def quantities(self, state: Mapping[str, Expression]) -> dict[str, Expression]:
        speeds_physical = ComponentSum(Absolute(ToPhysical(state[self.variable])))
        return {"largest_speed": Maximum(speeds_physical)}

    @override
    def propose(self, quantities: Mapping[str, float]) -> float:
        speed = quantities["largest_speed"] / self.mesh.spacing
        if self._cfl_number is not None:
            cfl_number = self._time_step * speed
            if cfl_number * self.max_growth > self.target:
                self._time_step *= self.target / cfl_number
            else:
                self._time_step *= self.max_growth
        self._cfl_number = self._time_step * speed
        return self._time_step


def _check_positive(name: str, value: float) -> None:
    if not (math.isfinite(value) and value > 0):
        raise ValueError(f"{name} must be positive and finite, got {value}")
