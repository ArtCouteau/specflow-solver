from collections.abc import Callable
from dataclasses import dataclass

import pytest
import torch

import closures
import decaying_hit
import spectra
from dns_runs import Runs

MESHES = (32, 64)
MODELS: dict[str, closures.Closure | None] = {
    "smagorinsky": closures.Smagorinsky(),
    "no_model": None,
}
MAX_ERROR = 0.2


@dataclass
class HITRuns:
    runs: Runs
    device: torch.device

    def errors(self, model: str, points: int) -> dict[int, float]:
        output = self.runs.output(
            f"{model}_{points}",
            lambda output: decaying_hit.build(
                points, output, MODELS[model], self.device
            ),
        )
        measured = decaying_hit.read_measured()
        return {
            station: decaying_hit.station_error(
                spectra.read_spectrum(output, station * decaying_hit.TIME_UNIT),
                measured[station],
                points,
            )
            for station in decaying_hit.STATIONS
        }


@pytest.fixture(scope="module")
def hit(cuda: torch.device, tmp_path_factory: pytest.TempPathFactory) -> HITRuns:
    return HITRuns(Runs(tmp_path_factory.mktemp("decaying_hit")), cuda)


def record(
    record_property: Callable[[str, object], None],
    model: str,
    points: int,
    errors: dict[int, float],
) -> None:
    for station, error in errors.items():
        record_property(f"error_energy_spectrum_{model}_{points}_{station}", error)


@pytest.mark.parametrize("points", MESHES)
def test_smagorinsky_matches_the_spectra_of_comte_bellot_and_corrsin(
    hit: HITRuns, record_property: Callable[[str, object], None], points: int
) -> None:
    smagorinsky = hit.errors("smagorinsky", points)
    record(record_property, "smagorinsky", points, smagorinsky)
    for station, error in smagorinsky.items():
        assert error < MAX_ERROR, station

    try:
        no_model = hit.errors("no_model", points)
    except Exception as failure:
        record_property(f"failure_no_model_{points}", repr(failure))
    else:
        record(record_property, "no_model", points, no_model)
