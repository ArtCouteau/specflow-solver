"""Diffusion of a variable."""

from typing import override

from collections.abc import Mapping

from specflow.graph.expressions import Constant, Expression
from specflow.numerics.geometry import WavenumbersSquared
from specflow.terms.base import DiffusiveTerm, LinearTerm


class Diffusion(LinearTerm, DiffusiveTerm):
    r"""The linear term $\alpha \nabla^2 q$ of a variable, with a constant $\alpha$."""

    def __init__(self, diffusivity: float) -> None:
        self._diffusivity = diffusivity
        self._multiplier = -diffusivity * WavenumbersSquared()

    @property
    @override
    def multiplier(self) -> Expression:
        return self._multiplier

    @override
    def diffusivity(self, state: Mapping[str, Expression]) -> Expression:
        return Constant(self._diffusivity)
