"""Drag on a variable."""

from typing import override

from specflow.graph.expressions import Constant, Expression
from specflow.terms.base import LinearTerm


class Drag(LinearTerm):
    r"""The linear term $-\mu q$ of a variable, with a constant $\mu$."""

    def __init__(self, coefficient: float) -> None:
        self._multiplier = Constant(-coefficient)

    @property
    @override
    def multiplier(self) -> Expression:
        return self._multiplier
