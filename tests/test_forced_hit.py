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

from specflow.outputs import TIME_SERIES_NAME
from specflow.processing.distributions import standardized_moments
from specflow.processing.statistics import TIME_STATISTICS_NAME

ROOT = Path(__file__).resolve().parents[1]
CASE = ROOT / "cases" / "forced_hit.py"
CPU_POINTS = 16
GPU_POINTS = 64
INTERRUPTED_SNAPSHOT = 30
TIME_SERIES = (
    "kinetic_energy",
    "fluctuation_kinetic_energy",
    "dissipation",
    "enstrophy",
    "injection_rate",
)
SAMPLED = (
    "advection_budget_spectrum",
    "diffusion_budget_spectrum",
    "energy_spectrum",
    "forcing_budget_spectrum",
    "longitudinal_derivative_counts",
    "longitudinal_derivative_moments",
)
SHELLS = ("shell_counts", "shell_wavenumbers")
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


def read_group(file: h5py.File, name: str) -> dict[str, torch.Tensor]:
    group = file[name]
    assert isinstance(group, h5py.Group)
    return {str(key): read_dataset(file, f"{name}/{key}") for key in group}


def read_file(path: Path) -> dict[str, torch.Tensor]:
    entries: dict[str, torch.Tensor] = {}
    with h5py.File(path, "r") as file:

        def collect(name: str, item: object) -> None:
            if isinstance(item, h5py.Dataset):
                entries[name] = torch.as_tensor(item[()])

        file.visititems(collect)
    return entries


def read_window(path: Path) -> dict[str, torch.Tensor]:
    with h5py.File(path / TIME_STATISTICS_NAME, "r") as statistics:
        return {
            f"{kind}/{name}": read_dataset(statistics, f"{kind}/{name}")
            for kind in ("mean", "standard_error")
            for name in (*TIME_SERIES, *SAMPLED)
        }


def skewness(window: dict[str, torch.Tensor]) -> float:
    moments = window["mean/longitudinal_derivative_moments"].mean(dim=-1)
    return standardized_moments(moments)[2].item()


def interrupt(source: Path, target: Path, snapshot: int) -> None:
    target.mkdir()
    for index in range(snapshot + 1):
        name = f"snapshot_{index:06d}.h5"
        shutil.copy(source / name, target / name)
    for name in (TIME_SERIES_NAME, TIME_STATISTICS_NAME):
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


def test_the_time_series_stacks_the_energy_budget_of_every_snapshot(
    cpu_output: Path,
) -> None:
    steps: list[int] = []
    energies: list[torch.Tensor] = []
    for path in sorted(cpu_output.glob("snapshot_*.h5")):
        with h5py.File(path, "r") as snapshot:
            steps.append(int(torch.as_tensor(snapshot.attrs["step"]).item()))
            energies.append(read_dataset(snapshot, "diagnostics/kinetic_energy"))

    with h5py.File(cpu_output / TIME_SERIES_NAME, "r") as series:
        names = {str(name) for name in series}
        series_steps = read_dataset(series, "step")
        series_energies = read_dataset(series, "kinetic_energy")

    assert names == {"time", "step", *TIME_SERIES}
    assert torch.equal(series_steps, torch.tensor(steps))
    assert torch.equal(series_energies, torch.stack(energies))


def test_each_snapshot_holds_its_diagnostics_and_the_forcing_state(
    cpu_output: Path,
) -> None:
    paths = sorted(cpu_output.glob("snapshot_*.h5"))

    assert len(paths) == 61
    for path in paths:
        with h5py.File(path, "r") as snapshot:
            sampled = read_group(snapshot, "diagnostics")
            forcing = read_group(snapshot, "stochastic_processes/forcing")
            groups = {str(name) for name in snapshot}
        assert groups == {"diagnostics", "state", "stochastic_processes"}
        assert sorted(sampled) == sorted((*SAMPLED, *SHELLS, *TIME_SERIES))
        assert sorted(forcing) == ["generator", "values"]
        shells = sampled["shell_wavenumbers"].shape
        assert sampled["shell_counts"].sum().item() == CPU_POINTS**3
        for name in ("energy_spectrum", "forcing_budget_spectrum"):
            assert sampled[name].shape == shells
        assert sampled["forcing_budget_spectrum"][3:].abs().max().item() == 0.0


def test_the_case_writes_the_window_statistic_of_its_output(
    cpu_output: Path,
) -> None:
    with h5py.File(cpu_output / TIME_STATISTICS_NAME, "r") as statistics:
        samples = int(torch.as_tensor(statistics.attrs["samples"]).item())
        block_length = int(torch.as_tensor(statistics.attrs["block_length"]).item())

    window = read_window(cpu_output)

    assert samples // block_length >= 10
    for name in TIME_SERIES:
        assert window[f"standard_error/{name}"].item() > 0


def test_the_case_logs_the_window_statistic(tmp_path: Path) -> None:
    window_names = (
        "injection rate",
        "dissipation",
        "Re_lambda",
        "kappa_max eta",
        "skewness",
    )

    logged = run_case(CPU_POINTS, tmp_path / "output").stderr

    for name in window_names:
        assert name in logged


def test_resume_continues_an_interrupted_run_to_the_same_output(
    cpu_output: Path, tmp_path: Path
) -> None:
    interrupted = tmp_path / "interrupted"
    interrupt(cpu_output, interrupted, INTERRUPTED_SNAPSHOT)

    run_case(CPU_POINTS, interrupted, "--resume")

    assert_same_output(interrupted, cpu_output)


def test_resume_of_a_finished_run_rebuilds_the_same_output(
    cpu_output: Path, tmp_path: Path
) -> None:
    finished = tmp_path / "finished"
    shutil.copytree(cpu_output, finished)
    snapshots = sorted(finished.glob("snapshot_*.h5"))
    before = [path.read_bytes() for path in snapshots]

    run_case(CPU_POINTS, finished, "--resume")

    assert [path.read_bytes() for path in snapshots] == before
    assert_same_output(finished, cpu_output)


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
    dissipation = window["mean/dissipation"].item()
    errors = (
        window["standard_error/injection_rate"].item()
        + window["standard_error/dissipation"].item()
    )
    record_property("wall_time", time.perf_counter() - wall_start)
    record_property("log", logged)
    assert math.isfinite(injection)
    assert abs(injection - dissipation) <= 2 * errors
    assert SKEWNESS_RANGE[0] <= skewness(window) <= SKEWNESS_RANGE[1]
