import math
import os
import shutil
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path

import h5py
import pytest
import torch

from specflow.graph.expressions import Input
from specflow.graph.plan import evaluate
from specflow.mesh import Mesh
from specflow.numerics.decomposition import SerialDecomposition
from specflow.numerics.distributions import StandardizedMoments
from specflow.outputs import TIME_STATISTICS_NAME

ROOT = Path(__file__).resolve().parents[1]
CASE = ROOT / "cases" / "forced_hit.py"
CPU_POINTS = 16
GPU_POINTS = 64
INTERRUPTED_SNAPSHOT = 30
TIME_SERIES_FILES = ("time_series.h5", "planes.h5")
SCALARS = (
    "kinetic_energy",
    "fluctuation_kinetic_energy",
    "dissipation_rate",
    "enstrophy",
    "injection_rate",
)
AVERAGED = (
    "advection_budget_spectrum",
    "diffusion_budget_spectrum",
    "energy_spectrum",
    "forcing_budget_spectrum",
    "longitudinal_derivative_counts",
    "longitudinal_derivative_moments",
)
SKEWNESS_RANGE = (-0.6, -0.4)


def run_case(
    points: int, output: Path, *options: str, cpu: bool = True
) -> subprocess.CompletedProcess[str]:
    environment = dict(os.environ)
    if cpu:
        environment["CUDA_VISIBLE_DEVICES"] = ""
    return subprocess.run(
        [sys.executable, str(CASE), str(points), "--output", str(output), *options],
        check=True,
        capture_output=True,
        text=True,
        env=environment,
    )


@pytest.fixture(scope="module")
def cpu_output(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("forced_hit") / "output"
    run_case(CPU_POINTS, path)
    return path


def read_dataset(file: h5py.File, name: str) -> torch.Tensor:
    dataset = file[name]
    assert isinstance(dataset, h5py.Dataset)
    return torch.as_tensor(dataset[()])


def read_file(path: Path) -> dict[str, torch.Tensor]:
    entries: dict[str, torch.Tensor] = {}
    with h5py.File(path, "r") as file:

        def collect(name: str, item: object) -> None:
            if isinstance(item, h5py.Dataset) and name != "commit":
                entries[name] = torch.as_tensor(item[()])

        file.visititems(collect)
    return entries


def read_window(path: Path) -> dict[str, torch.Tensor]:
    with h5py.File(path / TIME_STATISTICS_NAME, "r") as statistics:
        return {
            f"{kind}/{name}": read_dataset(statistics, f"{kind}/{name}")
            for kind in ("mean", "standard_error")
            for name in (*SCALARS, *AVERAGED)
        }


def skewness(window: dict[str, torch.Tensor], points: int) -> float:
    mesh = Mesh(points, 2 * math.pi, 3, SerialDecomposition(points, 3))
    moments = window["mean/longitudinal_derivative_moments"].mean(dim=-1)
    standardized = evaluate(
        StandardizedMoments(Input("moments")), mesh, moments=moments
    )
    return standardized[2].item()


def interrupt(source: Path, target: Path, snapshot: int) -> None:
    target.mkdir()
    for index in range(snapshot + 1):
        name = f"snapshot_{index:06d}.h5"
        shutil.copy(source / name, target / name)
    for name in TIME_SERIES_FILES:
        shutil.copy(source / name, target / name)


def read_output(path: Path) -> dict[str, dict[str, torch.Tensor]]:
    return {file.name: read_file(file) for file in sorted(path.glob("*.h5"))}


def assert_same_output(output: Path, expected: Path) -> None:
    files, expected_files = read_output(output), read_output(expected)
    assert files.keys() == expected_files.keys()
    for name, whole in expected_files.items():
        assert files[name].keys() == whole.keys(), name
        for key, tensor in whole.items():
            assert torch.equal(files[name][key], tensor), (name, key)


def test_resume_continues_an_interrupted_run_to_the_same_output(
    cpu_output: Path, tmp_path: Path
) -> None:
    interrupted = tmp_path / "interrupted"
    interrupt(cpu_output, interrupted, INTERRUPTED_SNAPSHOT)

    run_case(CPU_POINTS, interrupted, "--resume")

    assert_same_output(interrupted, cpu_output)


@pytest.mark.gpu
def test_the_forced_flow_balances_injection_and_dissipation(
    tmp_path: Path, record_property: Callable[[str, object], None]
) -> None:
    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA device")
    output = tmp_path / "output"
    wall_start = time.perf_counter()

    logged = run_case(GPU_POINTS, output, cpu=False).stderr

    window = read_window(output)
    injection = window["mean/injection_rate"].item()
    dissipation = window["mean/dissipation_rate"].item()
    errors = (
        window["standard_error/injection_rate"].item()
        + window["standard_error/dissipation_rate"].item()
    )
    record_property("wall_time", time.perf_counter() - wall_start)
    record_property("log", logged)
    assert math.isfinite(injection)
    assert abs(injection - dissipation) <= 2 * errors
    assert SKEWNESS_RANGE[0] <= skewness(window, GPU_POINTS) <= SKEWNESS_RANGE[1]
