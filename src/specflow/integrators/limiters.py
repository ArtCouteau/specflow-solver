"""Time-step limiters, each bounding the time step an integrator proposes."""

import math
from collections.abc import Sequence
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import override

from specflow.graph.expressions import Expression, total
from specflow.graph.state import State
from specflow.physics.kinematics import CFLRate, DiffusionRate
from specflow.terms.base import DiffusiveTerm


class TimeStepLimiter(ABC):
    r"""A rule bounding the time step by $\mathrm{target} / \mathrm{rate}$.

    Its value at a proposed time step $\Delta t$ is $\Delta t \, \mathrm{rate}$.
    A limiter holds no state.
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """The snake_case name of the limiter, used in logs."""

    @property
    @abstractmethod
    def target(self) -> float:
        """The value the limiter keeps the time step below."""

    @property
    @abstractmethod
    def rate(self) -> Expression:
        """The rate, a 0-D expression in units of one over time."""


class CFLLimiter(TimeStepLimiter):
    """A limiter keeping the CFL number of an advecting velocity below a target."""

    def __init__(self, velocity_spectral: Expression, target: float) -> None:
        if not (math.isfinite(target) and target > 0):
            raise ValueError(f"CFL target must be positive and finite, got {target}")
        self._rate = CFLRate(velocity_spectral)
        self._target = target

    @property
    @override
    def name(self) -> str:
        return "cfl"

    @property
    @override
    def target(self) -> float:
        return self._target

    @property
    @override
    def rate(self) -> Expression:
        return self._rate


class DiffusionLimiter(TimeStepLimiter):
    """A limiter keeping the diffusion number of diffusive terms below a target.

    Its rate takes one maximum over the sum of the diffusivities of its terms,
    which all act on one variable.
    """

    def __init__(
        self, terms: Sequence[DiffusiveTerm], target: float, state: State
    ) -> None:
        if not (math.isfinite(target) and target > 0):
            raise ValueError(
                f"Diffusion target must be positive and finite, got {target}"
            )
        self._rate = DiffusionRate(total([term.diffusivity(state) for term in terms]))
        self._target = target

    @property
    @override
    def name(self) -> str:
        return "diffusion"

    @property
    @override
    def target(self) -> float:
        return self._target

    @property
    @override
    def rate(self) -> Expression:
        return self._rate


@dataclass(frozen=True)
class Limit:
    """A limiter's value at the proposed time step and its maximum time step."""

    value: float
    max_time_step: float
