"""The state of a run: the leaves of its variables and of its time."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from typing import TYPE_CHECKING, override

import torch

from specflow.graph.expressions import Leaf

if TYPE_CHECKING:
    from specflow.mesh import Mesh

TIME = "time"


class State(Mapping[str, Leaf]):
    """The leaf of each variable, by name, and the leaf of the time.

    A state wraps the tensors it is given, without cloning them: a run evolves
    it in place, copying each new state into them and filling the time.
    """

    def __init__(
        self, mesh: Mesh, variables: Mapping[str, torch.Tensor], time: float = 0.0
    ) -> None:
        self.mesh = mesh
        self._leaves = {name: Leaf(name, t) for name, t in variables.items()}
        self.time = Leaf(TIME, torch.tensor(time, dtype=mesh.dtype, device=mesh.device))

    @override
    def __getitem__(self, name: str) -> Leaf:
        return self._leaves[name]

    @override
    def __iter__(self) -> Iterator[str]:
        return iter(self._leaves)

    @override
    def __len__(self) -> int:
        return len(self._leaves)

    @property
    def tensors(self) -> dict[str, torch.Tensor]:
        """The tensor of each variable, by name, which the state updates in place."""
        return {name: leaf.tensor for name, leaf in self._leaves.items()}

    def update(self, variables: Mapping[str, torch.Tensor], time: float) -> None:
        """Copy the tensor of each variable into the state and fill its time."""
        for name, leaf in self._leaves.items():
            leaf.tensor.copy_(variables[name])
        self.time.tensor.fill_(time)
