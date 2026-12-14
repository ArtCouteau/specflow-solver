"""What a run of a case needs, shared by the cases."""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import torch

from specflow.outputs import Outputs
from specflow.simulation import Simulation


def no_analysis() -> None:
    """Do nothing, for a case with no analysis of its outputs."""


@dataclass(frozen=True)
class Case:
    """A simulation with its outputs, end, reference and analysis.

    The initial state is built by ``initial`` when a run starts, so that the
    case holds no initial tensors while it runs.
    """

    simulation: Simulation
    outputs: Outputs
    initial: Callable[[], dict[str, torch.Tensor]]
    end: float
    reference: Path | None = None
    analysis: Callable[[], None] = no_analysis

    def run(self, end: float | None = None) -> None:
        """Run the case from its initial state up to ``end``, by default its end."""
        self.simulation.run(
            self.initial(), self.end if end is None else end, self.outputs
        )

    def resume(self, end: float | None = None) -> None:
        """Resume the case from its latest snapshot, up to ``end`` or its end."""
        self.simulation.resume(self.end if end is None else end, self.outputs)

    def analyze(self) -> None:
        """Analyze the outputs of a finished run."""
        self.analysis()
