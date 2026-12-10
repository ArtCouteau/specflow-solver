from collections.abc import Callable

import taylor_green_3d
from dns_runs import DNSRuns

LEVEL_OFF_SLACK = 0.1


def errors(dns: DNSRuns, points: int) -> dict[str, float]:
    reference = taylor_green_3d.read_reference(
        taylor_green_3d.REFERENCES[taylor_green_3d.REYNOLDS]
    )
    columns = taylor_green_3d.read_columns(dns.output(points))
    return taylor_green_3d.column_errors(columns, reference)


def record(
    record_property: Callable[[str, object], None],
    points: int,
    errors: dict[str, float],
) -> None:
    for name, error in errors.items():
        record_property(f"error_{name}_{points}", error)


def test_the_error_of_every_column_falls_from_64_to_128_to_256(
    dns: DNSRuns, record_property: Callable[[str, object], None]
) -> None:
    coarse, medium, fine = (errors(dns, points) for points in (64, 128, 256))

    for points, values in ((64, coarse), (128, medium), (256, fine)):
        record(record_property, points, values)
    for name in fine:
        assert coarse[name] > medium[name] > fine[name], name


def test_the_error_of_every_column_levels_off_at_512(
    dns: DNSRuns, record_property: Callable[[str, object], None]
) -> None:
    finest, fine = errors(dns, 512), errors(dns, 256)

    record(record_property, 512, finest)
    for name in fine:
        assert finest[name] <= fine[name] * (1 + LEVEL_OFF_SLACK), name
