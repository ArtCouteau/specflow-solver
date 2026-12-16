from pathlib import Path

import pytest
import torch

import taylor_green_benchmarks
from output_files import assert_same_output
from specflow.mesh import Mesh
from specflow.numerics.dealiasing import TwoThirdsRule
from specflow.numerics.spectral import SphericalMask
from specflow.terms import StressClosure, StressClosureSmagorinsky
from taylor_green_benchmarks import (
    CARREAU,
    NEWTONIAN,
    SMAGORINSKY,
    VELOCITY,
    Benchmark,
    Closure,
)

OWN_BENCHMARK = NEWTONIAN.path
SMAGORINSKY_BENCHMARK = SMAGORINSKY.path
CARREAU_BENCHMARK = CARREAU.path
OWN_BENCHMARK_REYNOLDS = 100
REYNOLDS = 1250
VISCOSITY = 1 / REYNOLDS
HELICITY_ROUND_OFF = 1e-12
SHORT_END = 0.2
TENDENCY_RATES = ("kinetic_energy_rate", "enstrophy_rate")


def zero_coefficient(mesh: Mesh, viscosity: float) -> StressClosure:
    return StressClosureSmagorinsky(
        velocity=VELOCITY,
        coefficient=0.0,
        width=mesh.length / (TwoThirdsRule.radius * mesh.points),
        filter_spectral=SphericalMask(TwoThirdsRule.radius),
    )


def read_rows(path: Path) -> torch.Tensor:
    rows = [
        [float(value) for value in line.split()]
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.startswith("#")
    ]
    return torch.tensor(rows, dtype=torch.float64)


def read_columns(path: Path) -> dict[str, torch.Tensor]:
    names = path.read_text(encoding="utf-8").splitlines()[3].split()[1:]
    rows = read_rows(path)
    return {name: rows[:, index] for index, name in enumerate(names)}


def assert_reproduces(output: Path, benchmark: Path, rtol: float = 1e-10) -> None:
    columns, expected = read_columns(output), read_columns(benchmark)
    assert columns.keys() == expected.keys()
    assert torch.equal(columns["step"], expected["step"])
    for name in columns.keys() - {"step", "helicity"}:
        torch.testing.assert_close(columns[name], expected[name], rtol=rtol, atol=0)
    bound = 2 * torch.sqrt(columns["kinetic_energy"] * columns["enstrophy"])
    assert torch.all(columns["helicity"].abs() <= HELICITY_ROUND_OFF * bound)


def assert_rate_is_minus_the_total_dissipation(
    path: Path, closure_column: str | None
) -> None:
    columns = read_columns(path)
    total = columns["dissipation_rate"].clone()
    if closure_column is not None:
        total += columns[closure_column]
    torch.testing.assert_close(
        columns["kinetic_energy_rate"], -total, rtol=1e-10, atol=0
    )


def test_the_32_run_reproduces_our_own_benchmark_at_every_output_time(
    tmp_path: Path,
) -> None:
    output = tmp_path / OWN_BENCHMARK.name

    taylor_green_benchmarks.write(NEWTONIAN, output)

    rows = read_rows(output)
    initial = rows[0, 2:5].tolist()
    closed_forms = [1 / 8, 3 / 8, 0.75 / OWN_BENCHMARK_REYNOLDS]
    assert initial == pytest.approx(closed_forms, rel=1e-12)
    assert_reproduces(output, OWN_BENCHMARK)
    assert_rate_is_minus_the_total_dissipation(OWN_BENCHMARK, None)


def test_the_32_run_with_smagorinsky_reproduces_its_benchmark(tmp_path: Path) -> None:
    output = tmp_path / SMAGORINSKY_BENCHMARK.name

    taylor_green_benchmarks.write(SMAGORINSKY, output)

    rows = read_rows(output)
    initial = rows[0, 2:5].tolist()
    closed_forms = [1 / 8, 3 / 8, 0.75 * VISCOSITY]
    assert initial == pytest.approx(closed_forms, rel=1e-12)
    assert_reproduces(output, SMAGORINSKY_BENCHMARK)
    assert_rate_is_minus_the_total_dissipation(
        SMAGORINSKY_BENCHMARK, "residual_dissipation_rate"
    )


def test_the_32_run_with_carreau_reproduces_its_benchmark(tmp_path: Path) -> None:
    output = tmp_path / CARREAU_BENCHMARK.name

    taylor_green_benchmarks.write(CARREAU, output)

    assert_reproduces(output, CARREAU_BENCHMARK)
    assert_rate_is_minus_the_total_dissipation(
        CARREAU_BENCHMARK, "resolved_dissipation_rate"
    )


def test_smagorinsky_without_a_coefficient_is_the_newtonian_run(
    tmp_path: Path,
) -> None:
    newtonian, closed = tmp_path / "newtonian", tmp_path / "closed"
    newtonian_run = Benchmark(NEWTONIAN.path, REYNOLDS)
    closed_run = Benchmark(
        SMAGORINSKY.path,
        REYNOLDS,
        Closure(zero_coefficient, "residual_dissipation_rate", ""),
    )

    taylor_green_benchmarks.run(newtonian_run, newtonian, SHORT_END)
    taylor_green_benchmarks.run(closed_run, closed, SHORT_END)

    assert_same_output(closed, newtonian, TENDENCY_RATES)
