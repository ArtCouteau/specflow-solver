"""Requests that carry the expressions written as attributes of their dataset."""

from collections.abc import Mapping
from dataclasses import dataclass

from specflow.graph.expressions import Expression


@dataclass(frozen=True)
class WithAttributes:
    """A request and the expressions written as attributes of its dataset."""

    request: Expression
    attributes: Mapping[str, Expression]
