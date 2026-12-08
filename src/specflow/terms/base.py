"""The two kinds of terms of an equation.

A linear term is diagonal in spectral space: its contribution is its multiplier
times the equation's variable, and the multiplier enters the linear operator.
A nonlinear term builds its contribution as an expression of the state and the time,
and of the values of any stochastic process, read as the input named after the
process, which the run binds once per step. A term's expression is the only statement
of what it reads.
"""

from abc import ABC, abstractmethod
from collections.abc import Mapping

from specflow.graph.expressions import Expression


class LinearTerm(ABC):
    """A term fully described by one constant multiplier per wavenumber."""

    @property
    @abstractmethod
    def multiplier(self) -> Expression:
        """The multiplier of each wavenumber, broadcast over the components.

        It is built from operations with no operand, so that it reads no input.
        """


class NonlinearTerm(ABC):
    """A term evaluated from the state and the time."""

    @abstractmethod
    def contribution(
        self, state: Mapping[str, Expression], time: Expression
    ) -> Expression:
        """Return the term's contribution in spectral space, before any projection.

        ``state`` holds the expression of each variable, by name.
        """


type Term = LinearTerm | NonlinearTerm
