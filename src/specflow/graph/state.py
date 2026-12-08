"""The state of a run: the arguments of its variables and of its time."""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping
from typing import TYPE_CHECKING, override

import torch

from specflow.graph.expressions import Argument

if TYPE_CHECKING:
    from specflow.mesh import Mesh

TIME = "time"


class State(Mapping[str, Argument]):
    """The argument of each variable, by name, and the argument of the time.

    A state holds no tensor: ``populate`` makes the values a plan reads.
    """

    def __init__(self, mesh: Mesh, variables: Iterable[str]) -> None:
        names = list(variables)
        if TIME in names:
            raise ValueError(f"a variable cannot be named {TIME!r}")
        self.mesh = mesh
        self._arguments = {name: Argument(name) for name in [*names, TIME]}

    @override
    def __getitem__(self, name: str) -> Argument:
        return self._arguments[name]

    @override
    def __iter__(self) -> Iterator[str]:
        return iter(self._arguments)

    @override
    def __len__(self) -> int:
        return len(self._arguments)

    @property
    def variables(self) -> tuple[str, ...]:
        """The names of the variables, without the time."""
        return tuple(name for name in self._arguments if name != TIME)

    def populate(
        self, *, time: float, **variables: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        """Return the values of the state: the tensors given, and the time as 0-D.

        The names must be exactly the variables'.
        """
        if variables.keys() != set(self.variables):
            raise ValueError(
                f"the state has the variables {sorted(self.variables)}, "
                f"got {sorted(variables)}"
            )
        mesh = self.mesh
        tensor = torch.tensor(time, dtype=mesh.dtype, device=mesh.device)
        return {**variables, TIME: tensor}
