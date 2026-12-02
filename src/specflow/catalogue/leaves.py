"""The leaves of an expression, provided by the simulation at each output time."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import override

import torch

from specflow.catalogue.base import Context, Diagnostic, Field, Scalar, Spectral
from specflow.terms import Term


@dataclass(frozen=True)
class Variable(Field[Spectral]):
    """A variable of the state, by name."""

    name: str

    @property
    @override
    def space(self) -> type[Spectral]:
        return Spectral

    @property
    @override
    def inputs(self) -> tuple[Diagnostic, ...]:
        return ()

    @override
    def compute(self, inputs: Sequence[torch.Tensor], context: Context) -> torch.Tensor:
        return context.state[self.name]


@dataclass(frozen=True)
class Constant(Scalar):
    """A number, recorded as an attribute of every dataset using it.

    The attribute is named after the input it was passed as, and the value is in
    float64 whatever the mesh's dtype, so that it reads back exactly.
    """

    value: float

    @property
    @override
    def inputs(self) -> tuple[Diagnostic, ...]:
        return ()

    @override
    def compute(self, inputs: Sequence[torch.Tensor], context: Context) -> torch.Tensor:
        return torch.tensor(self.value, dtype=torch.float64, device=context.mesh.device)


@dataclass(frozen=True)
class Contribution(Field[Spectral]):
    """The contribution of a term instance of the case, with its projection."""

    term: Term

    @property
    @override
    def space(self) -> type[Spectral]:
        return Spectral

    @property
    @override
    def inputs(self) -> tuple[Diagnostic, ...]:
        return ()

    @override
    def compute(self, inputs: Sequence[torch.Tensor], context: Context) -> torch.Tensor:
        return context.contribution(self.term)


@dataclass(frozen=True)
class Time(Scalar):
    """The output time, in float64 whatever the mesh's dtype."""

    @property
    @override
    def inputs(self) -> tuple[Diagnostic, ...]:
        return ()

    @override
    def compute(self, inputs: Sequence[torch.Tensor], context: Context) -> torch.Tensor:
        mesh = context.mesh
        return torch.tensor(context.time, dtype=torch.float64, device=mesh.device)
