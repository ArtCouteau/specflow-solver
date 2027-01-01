from pathlib import Path

import torch

import forced_2d_turbulence_benchmark
from fields import make_mesh
from forced_2d_turbulence_benchmark import BENCHMARK, DRAG, END, LENGTH, POINTS
from output_files import read_columns
from specflow.processing.relative import write_relative_flux
from specflow.processing.statistics import read_window_statistic, window_statistic
from specflow.processing.time_series import TIME_SERIES

ROUND_OFF = 1e-10
FEWEST_ROWS = 10
WINDOW_START = 1.0
BLOCK_LENGTH = 4
RELATIVE = (
    ("relative_flux", "flux", "injection_rate"),
    ("relative_enstrophy_flux", "enstrophy_flux", "enstrophy_injection_rate"),
)


def test_the_128_run_reproduces_its_benchmark(tmp_path: Path) -> None:
    output = tmp_path / BENCHMARK.name

    forced_2d_turbulence_benchmark.write(output)

    columns, expected = read_columns(output), read_columns(BENCHMARK)
    assert columns.keys() == expected.keys()
    assert len(columns["time"]) > FEWEST_ROWS
    for name, column in expected.items():
        torch.testing.assert_close(columns[name], column, rtol=ROUND_OFF, atol=0)


def test_the_energy_budget_closes_and_the_relative_fluxes_are_window_mean_ratios(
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

    path = tmp_path / "forced_2d_turbulence_statistics.h5"
    window_statistic(
        tmp_path,
        time_series=TIME_SERIES,
        path=path,
        names=[name for _, *names in RELATIVE for name in names],
        start=WINDOW_START,
        end=END,
        block_length=BLOCK_LENGTH,
    )
    mesh = make_mesh(POINTS, 2, LENGTH)
    for name, flux, rate in RELATIVE:
        write_relative_flux(path, mesh, name, name, flux, rate)

    window = read_window_statistic(path)
    for name, flux, rate in RELATIVE:
        assert window[f"mean/{rate}"].item() > 0
        expected = window[f"mean/{flux}"] / window[f"mean/{rate}"]
        torch.testing.assert_close(window[name], expected, rtol=ROUND_OFF, atol=0)
