"""The two kinds of terms of an equation.

A linear term is diagonal in spectral space: its contribution is its multiplier
times the equation's variable, and the multiplier enters the linear operator.
A nonlinear term computes its contribution from the state, the time and the values
of the stochastic processes it declares, which are frozen over the stages of a step.
Both declare ``reads``, the state keys they read with the component shape expected
for each, ``()`` for a scalar and ``(d,)`` for a vector.
"""

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence

import torch

from specflow.physics.stochastic import StochasticProcess

type State = Mapping[str, torch.Tensor]


class LinearTerm(ABC):
    """A term fully described by one constant multiplier per wavenumber."""

    @property
    @abstractmethod
    def name(self) -> str:
        """The key of the term's contribution."""

    @property
    @abstractmethod
    def reads(self) -> Mapping[str, tuple[int, ...]]:
        """The component shape of each state key the term reads."""

    @property
    @abstractmethod
    def multiplier(self) -> torch.Tensor:
        """The multiplier of each wavenumber, broadcast over the components."""


class NonlinearTerm(ABC):
    """A term evaluated from the state and the time."""

    @property
    @abstractmethod
    def name(self) -> str:
        """The key of the term's contribution."""

    @property
    @abstractmethod
    def reads(self) -> Mapping[str, tuple[int, ...]]:
        """The component shape of each state key the term reads."""

    @property
    @abstractmethod
    def stochastic_processes(self) -> Sequence[StochasticProcess]:
        """The stochastic processes whose values the term reads."""

    @abstractmethod
    def contribution(self, state: State, time: float) -> torch.Tensor:
        """Return the term's contribution in spectral space, before any projection."""


type Term = LinearTerm | NonlinearTerm
