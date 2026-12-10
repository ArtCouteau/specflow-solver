from collections.abc import Callable

import pytest

import a_priori
from dns_runs import DNSRuns


@pytest.mark.parametrize("points", (128, 256, 512))
def test_the_a_priori_measures_of_smagorinsky_are_recorded(
    dns: DNSRuns, record_property: Callable[[str, object], None], points: int
) -> None:
    time, measures = a_priori.read(dns.output(points), points)

    for les_points, named in measures.items():
        for name, values in named.items():
            for instant, value in zip(time, values, strict=True):
                key = f"{name}_{les_points}_{points}_t{instant.item():.2f}"
                record_property(key, value.item())
