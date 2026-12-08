"""Time-step controllers, which propose the time step of each step of an integrator."""

import math
from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass
from typing import override

from specflow.graph.expressions import Expression
from specflow.mesh import Mesh
from specflow.numerics.reductions import Maximum
from specflow.numerics.component_axes import ComponentSum
from specflow.numerics.elementwise import Absolute
from specflow.numerics.spectral import ToPhysical


class TimeStepController(ABC):
    """The interface every time-step controller provides to an integrator."""

    @abstractmethod
    def reset(self, initial: float | None = None) -> None:
        """Forget earlier proposals, so that the next one is a run's first."""

    @abstractmethod
    def quantities(self, state: Mapping[str, Expression]) -> dict[str, Expression]:
        """Return the expressions the proposals read, by name."""

    @abstractmethod
    def propose(self, quantities: Mapping[str, float]) -> float:
        """Return the time step of the next step."""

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
    """A time step adapted to a target CFL number."""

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
