"""The contribution of one term of an equation, for the budget spectra.

It is computed from the state and the time only when a request reads it.
"""

from collections.abc import Sequence

import torch

from specflow.equation import Equation
from specflow.terms import State


def contribution_spectral(
    equations: Sequence[Equation],
    state: State,
    time: float,
    *,
    equation: str,
    term: str,
) -> torch.Tensor:
    """Return the projected contribution of term ``term`` of equation ``equation``.

    Raises:
        ValueError: No equation has the name ``equation``, or it has no term ``term``.
    """
    for candidate in equations:
        if candidate.name == equation:
            return candidate.contribution(term, state, time)
    raise ValueError(f"no equation named {equation!r}")
