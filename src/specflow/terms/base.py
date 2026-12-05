"""The two kinds of terms of an equation.

A linear term is diagonal in spectral space: its contribution is its multiplier
times the equation's variable, and the multiplier enters the linear operator.
A nonlinear term builds its contribution as an expression of the state and the time,
and of the values of the stochastic processes it declares, each read as the input
named after its process, which the run binds once per step. Both declare ``reads``,
the state keys they read with the component shape expected for each, ``()`` for a
scalar and ``(d,)`` for a vector.
"""

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence

import torch

from specflow.expressions import Expression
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
    def multiplier(self) -> Expression:
        """The multiplier of each wavenumber, broadcast over the components.

        It is built from operations with no operand, so that it reads no input.
        """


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
    def contribution(
        self, state: Mapping[str, Expression], time: Expression
    ) -> Expression:
        """Return the term's contribution in spectral space, before any projection.

        ``state`` holds the expression of each variable, by name.
        """


type Term = LinearTerm | NonlinearTerm
