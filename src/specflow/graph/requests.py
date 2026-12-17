"""Requests and diagnostics, the expressions that state their label and coordinates."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from specflow.graph.expressions import Composite, Expression

if TYPE_CHECKING:
    from specflow.mesh import Mesh


@dataclass(frozen=True)
class Coordinate:
    """The values along one axis, an expression of the mesh or the direction names."""

    name: str
    label: str
    values: Expression | tuple[str, ...]


@dataclass(frozen=True)
class Request:
    """An expression, its label, its coordinates in axis order and its attributes."""

    expression: Expression
    label: str
    coordinates: Sequence[Coordinate] = ()
    attributes: Mapping[str, Expression] = field(default_factory=dict[str, Expression])


@dataclass(frozen=True)
class Diagnostic(Composite, ABC):
    """A composite that states its own label and coordinates."""

    @abstractmethod
    def label(self) -> str:
        """Return the TeX symbol of the value."""

    @abstractmethod
    def coordinates(self, mesh: Mesh) -> tuple[Coordinate, ...]:
        """Return one coordinate per axis of the value, in axis order."""
