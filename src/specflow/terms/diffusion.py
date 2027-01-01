"""Diffusion of a variable."""

from dataclasses import dataclass
from typing import override

from specflow.graph.expressions import Expression
from specflow.numerics.geometry import WavenumbersSquared
from specflow.terms.base import LinearTerm


@dataclass(frozen=True, eq=False)
class Diffusion(LinearTerm):
    r"""The linear term $\alpha \nabla^2 q$ of a variable, with a constant $\alpha$."""

    diffusivity: float

    @property
    @override
    def multiplier(self) -> Expression:
        return -self.diffusivity * WavenumbersSquared()
