"""Diffusion of a variable."""

from typing import override

from specflow.graph.expressions import Expression
from specflow.numerics.operations import WavenumbersSquared
from specflow.terms.base import LinearTerm


class Diffusion(LinearTerm):
    r"""The linear term $\alpha \nabla^2 q$ of a variable, with a constant $\alpha$."""

    def __init__(self, diffusivity: float) -> None:
        self._multiplier = -diffusivity * WavenumbersSquared()

    @property
    @override
    def multiplier(self) -> Expression:
        return self._multiplier
