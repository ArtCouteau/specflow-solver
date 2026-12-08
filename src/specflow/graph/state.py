"""The state of a run: the arguments of its variables and of its time."""

from __future__ import annotations

import logging
from collections.abc import Iterable, Iterator, Mapping
from typing import TYPE_CHECKING, override

import torch

from specflow.graph.expressions import Argument

if TYPE_CHECKING:
    from specflow.mesh import Mesh

TIME = "time"

logger = logging.getLogger(__name__)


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
        self, variables: Mapping[str, torch.Tensor], time: float
    ) -> dict[str, torch.Tensor]:
        """Return the values of the state from tensors given from outside a run.

        The names must be exactly the variables', and the time is a 0-D tensor.
        The values are zero on the Nyquist modes, with a warning for each variable
        that was not.
        """
        if TIME in variables:
            raise ValueError(f"the variables hold {TIME!r}; the time is given apart")
        if set(variables) != set(self.variables):
            raise ValueError(
                f"the state has the variables {sorted(self.variables)}, "
                f"got {sorted(variables)}"
            )
        mesh = self.mesh
        values = {name: State._masked(name, v, mesh) for name, v in variables.items()}
        return {**values, TIME: self.time_value(time)}

    def time_value(self, time: float) -> torch.Tensor:
        """Return the value of the time: a 0-D tensor in the mesh's dtype."""
        return torch.tensor(time, dtype=self.mesh.dtype, device=self.mesh.device)

    @staticmethod
    def _masked(name: str, variable: torch.Tensor, mesh: Mesh) -> torch.Tensor:
        masked = variable * mesh.nyquist_mask
        if not torch.equal(masked, variable):
            logger.warning("zeroed the Nyquist modes of %r", name)
        return masked
