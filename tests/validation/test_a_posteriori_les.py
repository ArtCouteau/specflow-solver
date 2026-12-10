from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import pytest
import torch

import taylor_green_3d
from dns_runs import REYNOLDS, DNSRuns

MESHES = (64, 128)
SPECTRUM_TIME = 9.0
COLUMNS = ("energy", "energy_decay_rate")


@dataclass
class LESRuns:
    directory: Path
    device: torch.device
    outputs: dict[int, Path] = field(default_factory=dict[int, Path])

    def output(self, points: int) -> Path:
        if points not in self.outputs:
            output = self.directory / str(points)
            case = taylor_green_3d.build(
                points,
                REYNOLDS,
                output,
                taylor_green_3d.Smagorinsky(),
                device=self.device,
            )
            case.run()
            case.analyze()
            for snapshot in output.glob("snapshot_*.h5"):
                snapshot.unlink()
            self.outputs[points] = output
        return self.outputs[points]


@pytest.fixture(scope="module")
def les(cuda: torch.device, tmp_path_factory: pytest.TempPathFactory) -> LESRuns:
    return LESRuns(tmp_path_factory.mktemp("les"), cuda)


def errors(output: Path, dns: Path, points: int) -> dict[str, float]:
    reference = taylor_green_3d.read_reference(
        taylor_green_3d.REFERENCES[taylor_green_3d.REYNOLDS]
    )
    columns = taylor_green_3d.column_errors(
        taylor_green_3d.read_columns(output), reference
    )
    spectrum = taylor_green_3d.spectrum_error(
        taylor_green_3d.read_spectrum(output, SPECTRUM_TIME),
        taylor_green_3d.read_spectrum(dns, SPECTRUM_TIME),
        points,
    )
    return {**{name: columns[name] for name in COLUMNS}, "energy_spectrum": spectrum}


def record(
    record_property: Callable[[str, object], None],
    model: str,
    points: int,
    errors: dict[str, float],
) -> None:
    for name, error in errors.items():
        record_property(f"error_{name}_{model}_{points}", error)


@pytest.mark.parametrize("points", MESHES)
def test_smagorinsky_beats_the_run_without_a_model(
    les: LESRuns,
    dns: DNSRuns,
    record_property: Callable[[str, object], None],
    points: int,
) -> None:
    largest = dns.largest()
    smagorinsky = errors(les.output(points), largest, points)
    no_model = errors(dns.output(points), largest, points)

    record(record_property, "smagorinsky", points, smagorinsky)
    record(record_property, "no_model", points, no_model)
    for name in smagorinsky:
        assert smagorinsky[name] < no_model[name], name


def test_smagorinsky_at_128_beats_smagorinsky_at_64(
    les: LESRuns, dns: DNSRuns, record_property: Callable[[str, object], None]
) -> None:
    largest = dns.largest()
    coarse, fine = (errors(les.output(points), largest, points) for points in MESHES)

    record(record_property, "smagorinsky", MESHES[0], coarse)
    record(record_property, "smagorinsky", MESHES[1], fine)
    for name in fine:
        assert fine[name] < coarse[name], name
