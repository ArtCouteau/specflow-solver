"""Time-step limiters, each bounding the time step an integrator proposes."""

import math
from dataclasses import dataclass

from specflow.graph.expressions import Expression


@dataclass(frozen=True, eq=False)
class TimeStepLimiter:
    """A rule keeping the time step times the 0-D ``rate`` below ``target``."""

    name: str
    rate: Expression
    target: float

    def __post_init__(self) -> None:
        if not (math.isfinite(self.target) and self.target > 0):
            raise ValueError(
                f"{self.name} target must be positive and finite, got {self.target}"
            )


@dataclass(frozen=True)
class Limit:
    """A limiter's value at the proposed time step and its maximum time step."""

    value: float
    max_time_step: float
