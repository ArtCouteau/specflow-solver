from dataclasses import dataclass, field
from pathlib import Path

import pytest
import torch

import a_priori
import taylor_green_3d

REYNOLDS = 1250


@dataclass
class DNSRuns:
    directory: Path
    device: torch.device
    largest_mesh: int
    outputs: dict[int, Path] = field(default_factory=dict[int, Path])

    def output(self, points: int) -> Path:
        if points > self.largest_mesh:
            pytest.skip(f"the {points}^3 run is above --largest-mesh")
        if points not in self.outputs:
            output = self.directory / str(points)
            case = taylor_green_3d.build(
                points,
                REYNOLDS,
                output,
                device=self.device,
                extra_series=a_priori.series(points),
            )
            case.run()
            case.analyze()
            for snapshot in output.glob("snapshot_*.h5"):
                snapshot.unlink()
            self.outputs[points] = output
        return self.outputs[points]

    def largest(self) -> Path:
        return self.output(self.largest_mesh)
