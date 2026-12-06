"""The inputs a run binds by name, anew at each evaluation of a plan.

A run binds each variable by its name, ``time`` and ``time_step`` as 0-D tensors, and
the values of each stochastic process by its name. A ``State`` holds the tensor of each
variable, by name.
"""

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
    """Return the inputs a run binds, by name.

    Args:
        mesh: The mesh of the state.
        state: The tensor of each variable, by name.
        time: The time, bound as ``time``.
        time_step: The time step, bound as ``time_step``.
        stochastic_values: The values of each stochastic process, by name.

    Returns:
        Each variable, ``time`` and ``time_step`` as 0-D tensors in the mesh's dtype
        and on its device, and the values of each stochastic process.
    """
    scalars = {TIME: time, TIME_STEP: time_step}
    return {
        **state,
        **{
            name: torch.tensor(value, dtype=mesh.dtype, device=mesh.device)
            for name, value in scalars.items()
        },
        **stochastic_values,
    }
