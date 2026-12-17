"""The abstract bases of the terms of an equation."""

from abc import ABC, abstractmethod
from collections.abc import Mapping

from specflow.graph.expressions import Expression


class LinearTerm(ABC):
    """A term fully described by one constant multiplier per wavenumber."""

    @property
    @abstractmethod
    def multiplier(self) -> Expression:
        """The multiplier of each wavenumber, broadcast over the components."""


class NonlinearTerm(ABC):
    """A term evaluated from the state and the time."""

    @abstractmethod
    def contribution(
        self, state: Mapping[str, Expression], time: Expression
    ) -> Expression:
        """Return the term's contribution in spectral space, before any projection."""


type Term = LinearTerm | NonlinearTerm


class DiffusiveTerm(ABC):
    """A term whose explicit stability is bounded by a diffusivity."""

    @abstractmethod
    def diffusivity(self, state: Mapping[str, Expression]) -> Expression:
        """Return the diffusivity, a field at the mesh points or a 0-D constant."""
