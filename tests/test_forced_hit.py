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

from specflow.decomposition import SerialDecomposition
from specflow.mesh import Mesh
from specflow.outputs import TIME_SERIES_NAME, load_snapshot
from specflow.processing import diagnostics, distributions, operators, spectra
from specflow.processing.distributions import standardized_moments
from specflow.processing.spectra import Shells
from specflow.processing.statistics import TIME_STATISTICS_NAME

ROOT = Path(__file__).resolve().parents[1]
CASE = ROOT / "cases" / "forced_hit.py"
CPU_POINTS = 16
CPU_INTERVAL = 23
GPU_POINTS = 64
INTERRUPTED_SNAPSHOT = 30
WINDOW_START = 22.5
END = 67.5
DERIVATIVE_BOUND = 20.0
DERIVATIVE_BINS = 200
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
SHELLS = ("shell_counts", "shell_wavenumbers")
FOLLOWED = ("flux", "velocity_slice")
FIRST_ROWS_BEFORE_THE_OFFLINE_PASS = {
    "time": (0.0, 0.3262368633474616),
    "kinetic_energy": (0.5, 0.3638241593998499),
    "fluctuation_kinetic_energy": (0.5, 0.3638241593998499),
    "dissipation_rate": (0.5155961530810942, 0.35707411110090637),
    "enstrophy": (3.014090567601625, 2.0873967033549627),
    "injection_rate": (0.02202603779553224, 0.04194054640188673),
}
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
            if isinstance(item, h5py.Dataset) and name != "commit":
                entries[name] = torch.as_tensor(item[()])

        file.visititems(collect)
    return entries


def read_series(path: Path) -> dict[str, torch.Tensor]:
    with h5py.File(path / TIME_SERIES_NAME, "r") as series:
        return {
            name: read_dataset(series, name)
            for name in map(str, series)
            if name != "commit"
        }


def read_window(path: Path) -> dict[str, torch.Tensor]:
    with h5py.File(path / TIME_STATISTICS_NAME, "r") as statistics:
        return {
            f"{kind}/{name}": read_dataset(statistics, f"{kind}/{name}")
            for kind in ("mean", "standard_error")
            for name in (*SCALARS, *AVERAGED)
        }


def skewness(window: dict[str, torch.Tensor]) -> float:
    moments = window["mean/longitudinal_derivative_moments"].mean(dim=-1)
    return standardized_moments(moments)[2].item()


def interrupt(source: Path, target: Path, snapshot: int) -> None:
    target.mkdir()
    for index in range(snapshot + 1):
        name = f"snapshot_{index:06d}.h5"
        shutil.copy(source / name, target / name)
    shutil.copy(source / TIME_SERIES_NAME, target / TIME_SERIES_NAME)


def read_output(path: Path) -> dict[str, dict[str, torch.Tensor]]:
    return {file.name: read_file(file) for file in sorted(path.glob("*.h5"))}


def assert_same_output(output: Path, expected: Path) -> None:
    files, expected_files = read_output(output), read_output(expected)
    assert files.keys() == expected_files.keys()
    for name, whole in expected_files.items():
        assert files[name].keys() == whole.keys(), name
        for key, tensor in whole.items():
            assert torch.equal(files[name][key], tensor), (name, key)


def direct_values(
    mesh: Mesh, velocity_spectral: torch.Tensor, advection_budget: torch.Tensor
) -> dict[str, torch.Tensor]:
    shells = Shells(mesh)
    derivatives_physical = diagnostics.longitudinal_derivatives_physical(
        mesh, velocity_spectral
    )
    velocity_physical = operators.to_physical(mesh, velocity_spectral)
    return {
        "kinetic_energy": diagnostics.kinetic_energy(mesh, velocity_spectral),
        "fluctuation_kinetic_energy": diagnostics.fluctuation_kinetic_energy(
            mesh, velocity_spectral
        ),
        "enstrophy": diagnostics.enstrophy(mesh, velocity_spectral),
        "shell_wavenumbers": spectra.shell_wavenumbers(shells),
        "shell_counts": spectra.shell_counts(shells),
        "energy_spectrum": spectra.energy_spectrum(shells, velocity_spectral),
        "flux": spectra.flux(shells, advection_budget),
        "longitudinal_derivative_moments": distributions.raw_moments(
            mesh, derivatives_physical
        ),
        "longitudinal_derivative_counts": distributions.histogram(
            mesh, derivatives_physical, bound=DERIVATIVE_BOUND, bins=DERIVATIVE_BINS
        ),
        "velocity_slice": operators.z_slice(mesh, velocity_physical),
    }


def test_the_time_series_holds_every_request_every_interval_from_step_0(
    cpu_output: Path,
) -> None:
    series = read_series(cpu_output)

    rows = len(series["step"])
    shells = series["shell_wavenumbers"].shape
    assert series.keys() == {"time", "step", *SCALARS, *AVERAGED, *SHELLS, *FOLLOWED}
    assert torch.equal(series["step"], torch.arange(rows) * CPU_INTERVAL)
    for name in SCALARS:
        assert series[name].shape == (rows,)
    assert torch.all(series["shell_counts"].sum(dim=-1) == CPU_POINTS**3)
    for name in ("energy_spectrum", "forcing_budget_spectrum", "flux"):
        assert series[name].shape == shells
    assert series["forcing_budget_spectrum"][:, 3:].abs().max().item() == 0.0
    assert series["longitudinal_derivative_moments"].shape == (rows, 4, 3)
    assert series["longitudinal_derivative_counts"].shape == (
        rows,
        3,
        DERIVATIVE_BINS + 2,
    )
    assert series["velocity_slice"].shape == (rows, 3, CPU_POINTS, CPU_POINTS)


def test_the_first_rows_keep_the_values_from_before_the_offline_pass(
    cpu_output: Path,
) -> None:
    series = read_series(cpu_output)

    for name, values in FIRST_ROWS_BEFORE_THE_OFFLINE_PASS.items():
        assert series[name][:2].tolist() == pytest.approx(values, rel=1e-12), name


def test_the_rows_at_snapshot_steps_equal_direct_calls_on_the_snapshot(
    cpu_output: Path,
) -> None:
    mesh = Mesh(CPU_POINTS, 2 * math.pi, 3, SerialDecomposition(CPU_POINTS, 3))
    series = read_series(cpu_output)
    rows = {int(step): row for row, step in enumerate(series["step"].tolist())}
    compared = 0

    for path in sorted(cpu_output.glob("snapshot_*.h5")):
        snapshot = load_snapshot(path, mesh)
        if snapshot.step not in rows:
            continue
        row = rows[snapshot.step]
        advection_budget = series["advection_budget_spectrum"][row]
        expected = direct_values(mesh, snapshot.state["velocity"], advection_budget)
        for name, value in expected.items():
            torch.testing.assert_close(
                series[name][row], value, rtol=1e-12, atol=1e-14, msg=name
            )
        compared += 1

    assert compared >= 1


def test_each_snapshot_holds_only_the_state_and_the_forcing_state(
    cpu_output: Path,
) -> None:
    paths = sorted(cpu_output.glob("snapshot_*.h5"))

    assert len(paths) == 61
    for path in paths:
        with h5py.File(path, "r") as snapshot:
            forcing = read_group(snapshot, "stochastic_processes/forcing")
            groups = {str(name) for name in snapshot}
        assert groups == {"state", "stochastic_processes"}
        assert sorted(forcing) == ["generator", "values"]


def test_the_case_writes_the_window_statistic_of_its_time_series(
    cpu_output: Path,
) -> None:
    with h5py.File(cpu_output / TIME_STATISTICS_NAME, "r") as statistics:
        samples = int(torch.as_tensor(statistics.attrs["samples"]).item())
        block_length = int(torch.as_tensor(statistics.attrs["block_length"]).item())
    times = read_series(cpu_output)["time"]

    window = read_window(cpu_output)

    assert samples == int(((WINDOW_START <= times) & (times <= END)).sum().item())
    assert samples // block_length >= 5
    for name in SCALARS:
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


def test_resume_of_a_finished_run_logs_its_window_and_writes_nothing(
    cpu_output: Path, tmp_path: Path
) -> None:
    finished = tmp_path / "finished"
    shutil.copytree(cpu_output, finished)
    before = {path.name: path.read_bytes() for path in finished.iterdir()}

    logged = run_case(CPU_POINTS, finished, "--resume").stderr

    assert "injection rate" in logged
    assert "skewness" in logged
    assert {path.name: path.read_bytes() for path in finished.iterdir()} == before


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
    assert SKEWNESS_RANGE[0] <= skewness(window) <= SKEWNESS_RANGE[1]
