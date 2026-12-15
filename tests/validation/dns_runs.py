from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import pytest
import torch

import a_priori
import taylor_green_3d
from case import Case

REYNOLDS = 1250


@dataclass
class Runs:
    directory: Path
    outputs: dict[str, Path] = field(default_factory=dict[str, Path])
    failures: dict[str, str] = field(default_factory=dict[str, str])

    def output(self, name: str, build: Callable[[Path], Case]) -> Path:
        if name in self.failures:
            pytest.fail(
                f"the {name} run failed earlier: {self.failures[name]}",
                pytrace=False,
            )
        if name not in self.outputs:
            output = self.directory / name
            try:
                case = build(output)
                case.run()
                case.analyze()
            except Exception as error:
                self.failures[name] = f"{type(error).__name__}: {error}"
                raise
            for snapshot in output.glob("snapshot_*.h5"):
                snapshot.unlink()
            self.outputs[name] = output
        return self.outputs[name]


@dataclass
class DNSRuns:
    runs: Runs
    device: torch.device
    largest_mesh: int

    def output(self, points: int) -> Path:
        if points > self.largest_mesh:
            pytest.skip(f"the {points}^3 run is above --largest-mesh")
        return self.runs.output(
            str(points),
            lambda output: taylor_green_3d.build(
                points,
                REYNOLDS,
                output,
                device=self.device,
                extra_series=a_priori.series(points),
            ),
        )

    def largest(self) -> Path:
        return self.output(self.largest_mesh)
