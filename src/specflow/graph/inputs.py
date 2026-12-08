"""The inputs a run binds by name, anew at each evaluation of a plan."""

from collections.abc import Mapping

import torch

from specflow.mesh import Mesh

TIME = "time"
TIME_STEP = "time_step"

type State = Mapping[str, torch.Tensor]


def bind(
    mesh: Mesh,
    state: State,
    time: float,
    time_step: float,
    stochastic_values: Mapping[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    """Return the inputs a run binds, by name."""
    scalars = {TIME: time, TIME_STEP: time_step}
    return {
        **state,
        **{
            name: torch.tensor(value, dtype=mesh.dtype, device=mesh.device)
            for name, value in scalars.items()
        },
        **stochastic_values,
    }
