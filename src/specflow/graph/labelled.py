"""Requests that carry the expressions labelling their dataset."""

from collections.abc import Mapping
from dataclasses import dataclass

from specflow.graph.expressions import Expression


@dataclass(frozen=True)
class Labelled:
    """A request and the expressions that label its dataset."""

    request: Expression
    labels: Mapping[str, Expression]
