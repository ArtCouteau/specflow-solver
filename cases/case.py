"""What a run of a case needs, shared by the cases."""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import torch

from specflow.outputs import Outputs
from specflow.simulation import Simulation


COMPILE_MODES = ("off", "real", "complex")


def set_compile(simulation: Simulation, mode: str) -> None:
    """Have ``simulation`` compile its plans, by one of ``COMPILE_MODES``.

    ``off`` compiles nothing, ``real`` compiles the plans, and ``complex`` also
    splits their complex tensors into real pairs.
    """
    if mode not in COMPILE_MODES:
        raise ValueError(f"compile mode must be one of {COMPILE_MODES}, got {mode!r}")
    simulation.compile = mode != "off"
    simulation.compile_complex = mode == "complex"


def no_analysis() -> None:
    """Do nothing, for a case with no analysis of its outputs."""


@dataclass(frozen=True)
class Case:
    """A simulation with its outputs, initial state, end, reference and analysis."""

    simulation: Simulation
    outputs: Outputs
    initial: dict[str, torch.Tensor]
    end: float
    reference: Path | None = None
    analysis: Callable[[], None] = no_analysis

    def run(self, end: float | None = None) -> None:
        """Run the case from its initial state up to ``end``, by default its end."""
        self.simulation.run(
            self.initial, self.end if end is None else end, self.outputs
        )

    def resume(self, end: float | None = None) -> None:
        """Resume the case from its latest snapshot, up to ``end`` or its end."""
        self.simulation.resume(self.end if end is None else end, self.outputs)

    def analyze(self) -> None:
        """Analyze the outputs of a finished run."""
        self.analysis()
