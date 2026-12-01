"""The two kinds of terms of an equation.

A linear term is diagonal in spectral space: its contribution is its multiplier
times the equation's variable, and the multiplier enters the linear operator.
A nonlinear term computes its contribution from the state and the time. Both declare
``reads``, the state keys they read with the component shape expected for each,
``()`` for a scalar and ``(d,)`` for a vector. A stateful term is a nonlinear term
with a term state, frozen over the stages of a step and advanced once after it.
"""

from abc import ABC, abstractmethod
from collections.abc import Mapping

import torch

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

    @abstractmethod
    def contribution(self, state: State, time: float) -> torch.Tensor:
        """Return the term's contribution in spectral space, before any projection."""


class StatefulTerm(NonlinearTerm):
    """A nonlinear term with a term state, which the simulation alone advances.

    The simulation calls ``reset`` at the start of a run, ``load`` at the start of
    a resumed run and ``advance`` after every step, before any diagnostic.
    """

    @property
    @abstractmethod
    def term_state(self) -> Mapping[str, torch.Tensor]:
        """The tensors of the term state, by key."""

    @abstractmethod
    def load(self, term_state: Mapping[str, torch.Tensor]) -> None:
        """Set the term state from CPU tensors by key, copying them."""

    @abstractmethod
    def reset(self) -> None:
        """Set the term state to its initial value."""

    @abstractmethod
    def advance(self, time_step: float) -> None:
        """Advance the term state over a step of ``time_step``."""


type Term = LinearTerm | NonlinearTerm
