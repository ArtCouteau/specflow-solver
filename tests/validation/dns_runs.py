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
    outputs: dict[int, Path] = field(default_factory=dict[int, Path])
    failures: dict[int, str] = field(default_factory=dict[int, str])

    def output(self, points: int, build: Callable[[Path], Case]) -> Path:
        if points in self.failures:
            pytest.fail(
                f"the {points}^3 run failed earlier: {self.failures[points]}",
                pytrace=False,
            )
        if points not in self.outputs:
            output = self.directory / str(points)
            try:
                case = build(output)
                case.run()
                case.analyze()
            except Exception as error:
                self.failures[points] = f"{type(error).__name__}: {error}"
                raise
            for snapshot in output.glob("snapshot_*.h5"):
                snapshot.unlink()
            self.outputs[points] = output
        return self.outputs[points]


@dataclass
class DNSRuns:
    runs: Runs
    device: torch.device
    largest_mesh: int

    def output(self, points: int) -> Path:
        if points > self.largest_mesh:
            pytest.skip(f"the {points}^3 run is above --largest-mesh")
        return self.runs.output(
            points,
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
