from pathlib import Path

import torch

import forced_2d_turbulence_benchmark
from forced_2d_turbulence_benchmark import BENCHMARK, DRAG
from output_files import read_columns

ROUND_OFF = 1e-10


def test_the_64_run_reproduces_its_benchmark(tmp_path: Path) -> None:
    output = tmp_path / BENCHMARK.name

    forced_2d_turbulence_benchmark.write(output)

    columns, expected = read_columns(output), read_columns(BENCHMARK)
    assert columns.keys() == expected.keys()
    assert len(columns["time"]) > 10
    for name, column in expected.items():
        torch.testing.assert_close(columns[name], column, rtol=1e-10, atol=0)


def test_the_energy_rate_is_the_injection_less_the_viscous_and_drag_dissipation(
    tmp_path: Path,
) -> None:
    forced_2d_turbulence_benchmark.run(tmp_path)

    columns = forced_2d_turbulence_benchmark.read_time_series(tmp_path)

    rate = columns["kinetic_energy_rate"]
    budget = (
        columns["injection_rate"]
        - columns["dissipation_rate"]
        - columns["drag_dissipation_rate"]
    )
    scale = columns["injection_rate"].abs().max().item()
    assert scale > 0
    torch.testing.assert_close(rate, budget, rtol=0, atol=ROUND_OFF * scale)
    torch.testing.assert_close(
        columns["drag_dissipation_rate"],
        2 * DRAG * columns["kinetic_energy"],
        rtol=0,
        atol=ROUND_OFF * scale,
    )
