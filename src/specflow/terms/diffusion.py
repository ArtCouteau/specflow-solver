"""Diffusion of a variable."""

from collections.abc import Mapping
from typing import override

import torch

from specflow.mesh import Mesh
from specflow.terms.base import LinearTerm


class Diffusion(LinearTerm):
    r"""The linear term $\alpha \nabla^2 q$ of a variable, with a constant $\alpha$."""

    def __init__(
        self,
        mesh: Mesh,
        variable: str,
        diffusivity: float,
        components: tuple[int, ...] = (),
    ) -> None:
        self._variable = variable
        self._components = components
        self._multiplier = mesh.wavenumbers_squared * -diffusivity

    @property
    @override
    def name(self) -> str:
        return "diffusion"

    @property
    @override
    def reads(self) -> Mapping[str, tuple[int, ...]]:
        return {self._variable: self._components}

    @property
    @override
    def multiplier(self) -> torch.Tensor:
        return self._multiplier
