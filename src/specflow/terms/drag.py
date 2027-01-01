"""Drag on a variable."""

from dataclasses import dataclass
from typing import override

from specflow.graph.expressions import Constant, Expression
from specflow.terms.base import LinearTerm


@dataclass(frozen=True, eq=False)
class Drag(LinearTerm):
    r"""The linear term $-\mu q$ of a variable, with a constant $\mu$."""

    coefficient: float

    @property
    @override
    def multiplier(self) -> Expression:
        return Constant(-self.coefficient)
