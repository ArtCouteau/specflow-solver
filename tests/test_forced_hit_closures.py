import os
import subprocess
import sys
from pathlib import Path

import h5py
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
POINTS = 16
CFL_TARGET = 0.5
DIFFUSION_TARGET = 0.1
CLOSURES = {
    "forced_hit_smagorinsky": "residual_dissipation_rate",
    "forced_hit_carreau": "resolved_dissipation_rate",
}


def run_case(name: str, output: Path) -> None:
    environment = dict(os.environ)
    environment["CUDA_VISIBLE_DEVICES"] = ""
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "cases" / f"{name}.py"),
            str(POINTS),
            "--output",
            str(output),
        ],
        check=True,
        capture_output=True,
        text=True,
        env=environment,
    )


def read_column(path: Path, name: str) -> torch.Tensor:
    with h5py.File(path, "r") as file:
        dataset = file[name]
        assert isinstance(dataset, h5py.Dataset)
        return torch.as_tensor(dataset[()])


@pytest.fixture(scope="module", params=list(CLOSURES))
def run(
    request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory
) -> tuple[str, Path]:
    name: str = request.param
    output = tmp_path_factory.mktemp(name) / "output"
    run_case(name, output)
    return name, output


def test_the_case_writes_the_dissipation_of_its_closure(
    run: tuple[str, Path],
) -> None:
    name, output = run
    dissipation = read_column(output / "time_series.h5", CLOSURES[name])
    assert dissipation.isfinite().all()
    assert (dissipation >= 0).all()
    assert dissipation[-1] > 0


def test_the_case_writes_the_moments_and_the_budget_of_its_viscosity(
    run: tuple[str, Path],
) -> None:
    name, output = run
    series = output / "time_series.h5"
    closure = name.removeprefix("forced_hit_")
    moments = read_column(series, "viscosity_moments")
    counts = read_column(series, "viscosity_counts")
    budget = read_column(series, f"{closure}_budget_spectrum")
    assert moments.isfinite().all()
    assert counts.sum(dim=-1).min() > 0
    assert budget.isfinite().all()


def test_the_limiters_bound_the_numbers_they_write(run: tuple[str, Path]) -> None:
    _, output = run
    cfl = read_column(output / "cfl_number.h5", "cfl_number")
    diffusion = read_column(output / "diffusion_number.h5", "diffusion_number")
    assert (cfl[1:] <= CFL_TARGET * (1 + 1e-12)).all()
    assert (diffusion[1:] <= DIFFUSION_TARGET * (1 + 1e-12)).all()
