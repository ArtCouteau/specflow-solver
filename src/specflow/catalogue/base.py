"""The diagnostic expressions of the catalogue and the kinds they come in.

An expression is a frozen dataclass deriving from ``Diagnostic``, holding its inputs
(other expressions) and its parameters as fields, equal and hashed by value, so that
equal expressions built separately are computed once. Its value is a plain tensor,
computed from the values of its inputs and the context of an output time. There are
three kinds: a field, generic over physical or spectral space, a profile, a function
over the shells, and a scalar.
"""

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import torch

from specflow.equation import Equation
from specflow.mesh import Mesh
from specflow.processing.spectra import Shells
from specflow.terms import State, Term


class Physical:
    """The space of a field held at the mesh points."""


class Spectral:
    """The space of a field held by its Fourier coefficients."""


@dataclass(frozen=True, eq=False)
class Context:
    """What an expression computes from besides its inputs, at one output time.

    Catalogue entries read the mesh and the shells; the state, the time and the
    equations are for the leaves.
    """

    mesh: Mesh
    shells: Shells
    state: State
    time: float
    equations: Sequence[Equation]

    def contribution(self, term: Term) -> torch.Tensor:
        """Return a term's projected contribution, from the equation holding it.

        Raises:
            ValueError: No equation holds the term.
        """
        for equation in self.equations:
            if any(held is term for held in equation.terms):
                return equation.contribution(term, self.state, self.time)
        raise ValueError(f"no equation holds the term {term.name!r}")


class Diagnostic(ABC):
    """An expression of the catalogue, computed once per output time.

    A subclass is a frozen dataclass, so that it is equal and hashed by value, and
    never modifies the values of its inputs.
    """

    @property
    @abstractmethod
    def inputs(self) -> tuple["Diagnostic", ...]:
        """The expressions whose values ``compute`` takes, in order."""

    @abstractmethod
    def compute(self, inputs: Sequence[torch.Tensor], context: Context) -> torch.Tensor:
        """Return the value, from the values of the inputs and the context."""

    @property
    def attributes(self) -> Mapping[str, float | tuple[float, ...]]:
        """What reading the value needs besides its constants, by attribute name."""
        return {}

    def misfits(self, mesh: Mesh) -> tuple[str, ...]:
        """Describe each parameter that does not fit the mesh, checked before step 0."""
        return ()


class Field[S: Physical | Spectral](Diagnostic):
    """A field, in physical or in spectral space."""

    @property
    @abstractmethod
    def space(self) -> type[S]:
        """The space of the field's value."""


class Profile(Diagnostic):
    """A function over the shells, on a last axis of shells."""


class Scalar(Diagnostic):
    """A value without spatial axes."""
