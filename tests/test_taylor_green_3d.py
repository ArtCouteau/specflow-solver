import math
import shutil
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import h5py
import pytest
import torch

from specflow import flows
from specflow.dealiasing import TwoThirdsDealiasing
from specflow.decomposition import SerialDecomposition
from specflow.equation import Equation
from specflow.integrators import IFRK4, CFLTimeStep
from specflow.mesh import Mesh
from specflow.outputs import (
    TIME_SERIES_NAME,
    Outputs,
    load_snapshot,
    snapshot_paths,
    snapshots,
)
from specflow.processing import diagnostics, distributions, spectra
from specflow.processing.evaluation import Request
from specflow.processing.spectra import Shells
from specflow.processing.statistics import Source, window_statistic
from specflow.simulation import Simulation
from specflow.terms import Diffusion, DivergenceAdvection

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "data" / "TGV_Re1600.dat"
CASE = ROOT / "cases" / "taylor_green_3d.py"
CASE_POINTS = 16
CASE_SNAPSHOTS = 5
CASE_REQUESTS_INTERVAL = 10
CASE_END = 20.0
CASE_BLOCK_LENGTH = 2
VISCOSITY = 1 / 1600
LENGTH = 2 * math.pi
CFL_TARGET = 0.5
INITIAL_TIME_STEP = 1e-3
DERIVATIVE_BOUND = 20.0
DERIVATIVE_BINS = 200
DIAGNOSTICS = ("energy", "dissipation_rate", "enstrophy")
AVERAGED = (
    "advection_budget_spectrum",
    "diffusion_budget_spectrum",
    "energy_spectrum",
    "longitudinal_derivative_counts",
    "longitudinal_derivative_moments",
)
SHELLS = ("shell_counts", "shell_wavenumbers")
REQUESTS = (*DIAGNOSTICS, *AVERAGED, *SHELLS)
END = 10.0
PEAK_DISSIPATION = 1.28486e-2
PEAK_DISSIPATION_TOLERANCE = 0.03
PEAK_TIME = 8.98
PEAK_TIME_TOLERANCE = 0.2
RESOLVED_END = 7.0
RESOLVED_TOLERANCE = 0.01


@dataclass(frozen=True)
class CaseRun:
    output: Path
    log: str


@pytest.fixture(scope="module")
def case_run(tmp_path_factory: pytest.TempPathFactory) -> CaseRun:
    path = tmp_path_factory.mktemp("taylor_green_3d") / "output"
    completed = subprocess.run(
        [sys.executable, str(CASE), str(CASE_POINTS), "--output", str(path)],
        check=True,
        capture_output=True,
        text=True,
    )
    return CaseRun(path, completed.stderr)


@pytest.fixture(scope="module")
def case_output(case_run: CaseRun) -> Path:
    return case_run.output


@pytest.fixture
def cuda() -> torch.device:
    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA device")
    return torch.device("cuda")


def read_reference() -> dict[str, torch.Tensor]:
    rows = [
        [float(value) for value in line.split()]
        for line in REFERENCE.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.startswith("#")
    ]
    columns = torch.tensor(rows, dtype=torch.float64).T
    return {
        "time": columns[0],
        "energy": columns[1],
        "dissipation_rate": columns[3],
        "enstrophy": columns[4],
    }


def make_mesh(points: int, device: torch.device) -> Mesh:
    return Mesh(points, LENGTH, 3, SerialDecomposition(points, 3), device=device)


def make_equation(mesh: Mesh) -> Equation:
    terms = [
        Diffusion(mesh, "velocity", VISCOSITY, components=(3,)),
        DivergenceAdvection(mesh, TwoThirdsDealiasing(mesh), "velocity"),
    ]
    return Equation("momentum", "velocity", terms, projection=mesh.project)


def run_taylor_green_3d(
    points: int, end: float, path: Path, device: torch.device
) -> dict[str, torch.Tensor]:
    mesh = make_mesh(points, device)
    requests: dict[str, Request] = {
        "energy": diagnostics.kinetic_energy,
        "dissipation_rate": diagnostics.dissipation_rate,
        "enstrophy": diagnostics.enstrophy,
    }
    constants = {"mesh": mesh, "viscosity": VISCOSITY}
    outputs = Outputs(path, END, requests, constants=constants)
    controller = CFLTimeStep(mesh, "velocity", CFL_TARGET, INITIAL_TIME_STEP)
    simulation = Simulation(mesh, [make_equation(mesh)], IFRK4(controller), outputs)
    velocity_physical = flows.taylor_green_3d_physical(mesh)
    state = {"velocity": mesh.decomposition.to_spectral(velocity_physical)}

    simulation.run(state, end)

    with h5py.File(path / TIME_SERIES_NAME, "r") as series:
        names = ("time", "step", *DIAGNOSTICS)
        return {name: read_dataset(series, name) for name in names}


def read_dataset(file: h5py.File, name: str) -> torch.Tensor:
    dataset = file[name]
    assert isinstance(dataset, h5py.Dataset)
    return torch.as_tensor(dataset[()])


def peak(time: torch.Tensor, values: torch.Tensor) -> tuple[float, float]:
    index = int(values.argmax().item())
    return time[index].item(), values[index].item()


def interpolate(
    time: torch.Tensor, reference_time: torch.Tensor, reference: torch.Tensor
) -> torch.Tensor:
    upper = torch.searchsorted(reference_time, time).clamp(1, len(reference_time) - 1)
    lower = upper - 1
    weight = (time - reference_time[lower]) / (
        reference_time[upper] - reference_time[lower]
    )
    return torch.lerp(reference[lower], reference[upper], weight)


def resolved_error(time: torch.Tensor, dissipation: torch.Tensor) -> float:
    reference = read_reference()
    resolved = time <= RESOLVED_END
    expected = interpolate(
        time[resolved], reference["time"], reference["dissipation_rate"]
    )
    return (dissipation[resolved] / expected - 1).abs().max().item()


def assert_matches_reference_curve(
    time: torch.Tensor, dissipation: torch.Tensor
) -> None:
    assert resolved_error(time, dissipation) <= RESOLVED_TOLERANCE


def assert_matches_reference_peak(
    time: torch.Tensor, dissipation: torch.Tensor
) -> None:
    peak_time, peak_dissipation = peak(time, dissipation)
    assert peak_dissipation == pytest.approx(
        PEAK_DISSIPATION, rel=PEAK_DISSIPATION_TOLERANCE
    )
    assert peak_time == pytest.approx(PEAK_TIME, abs=PEAK_TIME_TOLERANCE)


def test_initial_diagnostics_are_the_first_reference_row(tmp_path: Path) -> None:
    reference = read_reference()

    series = run_taylor_green_3d(16, 0.0, tmp_path, torch.device("cpu"))

    assert series["time"].shape == (1,)
    assert series["time"][0].item() == 0.0
    for name in DIAGNOSTICS:
        assert series[name][0].item() == pytest.approx(
            reference[name][0].item(), rel=1e-12
        )


def test_initial_dissipation_is_three_quarters_of_the_viscosity(
    tmp_path: Path,
) -> None:
    series = run_taylor_green_3d(16, 0.0, tmp_path, torch.device("cpu"))

    assert series["energy"][0].item() == pytest.approx(0.125, rel=1e-12)
    dissipation_rate = series["dissipation_rate"][0].item()
    assert dissipation_rate == pytest.approx(0.75 * VISCOSITY, rel=1e-12)
    assert series["enstrophy"][0].item() == pytest.approx(0.375, rel=1e-12)


def test_a_short_run_matches_the_reference_at_every_step(tmp_path: Path) -> None:
    series = run_taylor_green_3d(16, 0.3, tmp_path, torch.device("cpu"))

    assert torch.equal(series["step"], torch.arange(len(series["step"])))
    assert series["time"][[0, -1]].tolist() == [0.0, 0.3]
    assert_matches_reference_curve(series["time"], series["dissipation_rate"])


def test_reference_dissipation_passes_both_checks() -> None:
    reference = read_reference()

    assert_matches_reference_curve(reference["time"], reference["dissipation_rate"])
    assert_matches_reference_peak(reference["time"], reference["dissipation_rate"])


@pytest.mark.parametrize("scale", [0.989, 1.011])
def test_curve_check_rejects_a_curve_off_by_more_than_one_percent(
    scale: float,
) -> None:
    reference = read_reference()

    with pytest.raises(AssertionError):
        assert_matches_reference_curve(
            reference["time"], reference["dissipation_rate"] * scale
        )


def test_curve_check_ignores_errors_after_the_resolved_end() -> None:
    reference = read_reference()
    scale = torch.where(reference["time"] > RESOLVED_END, 1.1, 1.0)

    assert_matches_reference_curve(
        reference["time"], reference["dissipation_rate"] * scale
    )


def test_curve_check_compares_at_the_simulated_times() -> None:
    reference = read_reference()
    time = torch.linspace(0.0, RESOLVED_END, 71, dtype=torch.float64)
    dissipation = interpolate(time, reference["time"], reference["dissipation_rate"])

    assert_matches_reference_curve(time, dissipation * 1.009)


@pytest.mark.parametrize("scale", [0.969, 1.031])
def test_peak_check_rejects_a_peak_off_by_more_than_three_percent(
    scale: float,
) -> None:
    reference = read_reference()

    with pytest.raises(AssertionError):
        assert_matches_reference_peak(
            reference["time"], reference["dissipation_rate"] * scale
        )


@pytest.mark.parametrize("shift", [-0.21, 0.21])
def test_peak_check_rejects_a_peak_off_by_more_than_the_time_tolerance(
    shift: float,
) -> None:
    reference = read_reference()

    with pytest.raises(AssertionError):
        assert_matches_reference_peak(
            reference["time"] + shift, reference["dissipation_rate"]
        )


@pytest.mark.parametrize("scale", [0.975, 1.025])
def test_peak_check_accepts_a_peak_within_the_tolerances(scale: float) -> None:
    reference = read_reference()

    assert_matches_reference_peak(
        reference["time"] - 0.18, reference["dissipation_rate"] * scale
    )


@pytest.mark.gpu
@pytest.mark.parametrize("points", [64, 128])
def test_coarser_meshes_against_the_reference(
    points: int,
    cuda: torch.device,
    tmp_path: Path,
    record_property: Callable[[str, object], None],
) -> None:
    series = run_taylor_green_3d(points, END, tmp_path, cuda)

    peak_time, peak_dissipation = peak(series["time"], series["dissipation_rate"])
    record_property("peak_time", peak_time)
    record_property("peak_dissipation", peak_dissipation)
    record_property("peak_time_error", peak_time - PEAK_TIME)
    record_property("peak_dissipation_error", peak_dissipation - PEAK_DISSIPATION)
    record_property(
        "resolved_error", resolved_error(series["time"], series["dissipation_rate"])
    )


@pytest.mark.gpu
def test_dissipation_at_256_matches_the_reference(
    cuda: torch.device, tmp_path: Path
) -> None:
    series = run_taylor_green_3d(256, END, tmp_path, cuda)

    assert_matches_reference_curve(series["time"], series["dissipation_rate"])
    assert_matches_reference_peak(series["time"], series["dissipation_rate"])


def read_series(path: Path) -> dict[str, torch.Tensor]:
    with h5py.File(path / TIME_SERIES_NAME, "r") as series:
        return {
            name: read_dataset(series, name)
            for name in map(str, series)
            if name != "commit"
        }


def read_output(path: Path) -> dict[str, dict[str, torch.Tensor]]:
    output: dict[str, dict[str, torch.Tensor]] = {}
    for file_path in sorted(path.glob("*.h5")):
        entries: dict[str, torch.Tensor] = {}
        with h5py.File(file_path, "r") as file:

            def collect(name: str, item: object) -> None:
                if isinstance(item, h5py.Dataset) and name != "commit":
                    entries[name] = torch.as_tensor(item[()])

            file.visititems(collect)
        output[file_path.name] = entries
    return output


def final_step(path: Path) -> int:
    mesh = make_mesh(CASE_POINTS, torch.device("cpu"))
    return load_snapshot(snapshot_paths(path)[-1], mesh).step


def test_the_case_writes_its_requests_every_ten_steps_into_the_time_series(
    case_output: Path,
) -> None:
    series = read_series(case_output)

    assert sorted(series) == sorted(("time", "step", *REQUESTS))
    steps = len(series["step"])
    sampled = torch.arange(0, final_step(case_output) + 1, CASE_REQUESTS_INTERVAL)
    assert torch.equal(series["step"], sampled)
    assert series["time"][0].item() == 0.0
    shells = series["shell_wavenumbers"].shape[1]
    for name in AVERAGED:
        if name.endswith("spectrum"):
            assert series[name].shape == (steps, shells)
    assert series["longitudinal_derivative_moments"].shape == (steps, 4, 3)
    assert series["shell_counts"].sum(-1).tolist() == [CASE_POINTS**3] * steps


def test_the_snapshots_hold_no_diagnostics(case_output: Path) -> None:
    paths = sorted(case_output.glob("snapshot_*.h5"))

    assert len(paths) == CASE_SNAPSHOTS
    for path in paths:
        with h5py.File(path, "r") as snapshot:
            assert "diagnostics" not in snapshot


def test_the_time_series_at_each_sampled_snapshot_equals_direct_calls_on_its_state(
    case_output: Path,
) -> None:
    mesh = make_mesh(CASE_POINTS, torch.device("cpu"))
    equation = make_equation(mesh)
    shells = Shells(mesh)
    series = read_series(case_output)
    rows = series["step"].tolist()
    checked: list[int] = []

    for snapshot in snapshots(case_output, mesh):
        if snapshot.step not in rows:
            continue
        velocity_spectral = snapshot.state["velocity"]
        contributions = equation.contributions(snapshot.state, snapshot.time)
        derivatives_physical = diagnostics.longitudinal_derivatives_physical(
            mesh, velocity_spectral
        )
        expected = {
            "energy": diagnostics.kinetic_energy(mesh, velocity_spectral),
            "dissipation_rate": diagnostics.dissipation_rate(
                mesh, velocity_spectral, VISCOSITY
            ),
            "enstrophy": diagnostics.enstrophy(mesh, velocity_spectral),
            "energy_spectrum": spectra.energy_spectrum(shells, velocity_spectral),
            "longitudinal_derivative_moments": distributions.raw_moments(
                mesh, derivatives_physical
            ),
            "longitudinal_derivative_counts": distributions.histogram(
                mesh,
                derivatives_physical,
                bound=DERIVATIVE_BOUND,
                bins=DERIVATIVE_BINS,
            ),
            "shell_wavenumbers": shells.wavenumbers,
            "shell_counts": shells.counts,
        }
        for term in ("advection", "diffusion"):
            expected[f"{term}_budget_spectrum"] = spectra.budget_spectrum(
                shells, velocity_spectral, contributions[term]
            )
        row = rows.index(snapshot.step)
        assert sorted(expected) == sorted(REQUESTS)
        for name, value in expected.items():
            assert torch.equal(series[name][row], value), (snapshot.step, name)
        checked.append(snapshot.step)

    assert checked[0] == 0
    assert len(checked) > 1


def test_the_spectra_close_on_the_scalars_at_every_row(case_output: Path) -> None:
    series = read_series(case_output)

    width = 2 * math.pi / LENGTH
    energy, diffusion, advection = (
        series[f"{name}_spectrum"].sum(-1) * width
        for name in ("energy", "diffusion_budget", "advection_budget")
    )
    torch.testing.assert_close(energy, series["energy"], rtol=1e-12, atol=0.0)
    dissipation_rate = series["dissipation_rate"]
    torch.testing.assert_close(diffusion, -dissipation_rate, rtol=1e-12, atol=0.0)
    torch.testing.assert_close(
        advection, torch.zeros_like(advection), rtol=0.0, atol=1e-14
    )


def test_the_counts_hold_every_point_of_each_component(case_output: Path) -> None:
    counts = read_series(case_output)["longitudinal_derivative_counts"]

    assert counts.dtype == torch.int64
    assert torch.all(counts.sum(-1) == CASE_POINTS**3)


def test_the_initial_moments_of_the_longitudinal_derivatives(
    case_output: Path,
) -> None:
    moments = read_series(case_output)["longitudinal_derivative_moments"][0]

    assert moments[0].tolist() == pytest.approx([0.0] * 3, abs=1e-15)
    assert moments[1].tolist() == pytest.approx([0.125, 0.125, 0.0], abs=1e-15)
    assert moments[2].tolist() == pytest.approx([0.0] * 3, abs=1e-15)
    assert moments[3].tolist() == pytest.approx([(3 / 8) ** 3] * 2 + [0.0], abs=1e-15)


def test_the_window_statistic_reads_the_time_series(
    case_output: Path, tmp_path: Path
) -> None:
    series = read_series(case_output)
    statistic = tmp_path / "time_statistics.h5"

    window_statistic(
        case_output,
        Source.TIME_SERIES,
        statistic,
        AVERAGED,
        0.0,
        CASE_END,
        CASE_BLOCK_LENGTH,
    )

    with h5py.File(statistic, "r") as average:
        assert average.attrs["samples"] == len(series["step"])
        for name in AVERAGED:
            for kind in ("mean", "standard_error"):
                shape = read_dataset(average, f"{kind}/{name}").shape
                assert shape == series[name].shape[1:]


def test_the_case_logs_the_peak_dissipation_of_its_time_series(
    case_run: CaseRun,
) -> None:
    series = read_series(case_run.output)

    peak_time, peak_dissipation = peak(series["time"], series["dissipation_rate"])

    expected = f"peak dissipation {peak_dissipation:.5g} at t = {peak_time:.4g};"
    assert expected in case_run.log


def test_a_resumed_run_reproduces_the_whole_output(
    case_output: Path, tmp_path: Path
) -> None:
    interrupted = tmp_path / "interrupted"
    interrupted.mkdir()
    for name in [f"snapshot_{index:06d}.h5" for index in range(3)] + [TIME_SERIES_NAME]:
        shutil.copy(case_output / name, interrupted / name)

    subprocess.run(
        [sys.executable, str(CASE), str(CASE_POINTS), "--output", str(interrupted)]
        + ["--resume"],
        check=True,
        capture_output=True,
    )

    whole, resumed = read_output(case_output), read_output(interrupted)
    assert resumed.keys() == whole.keys()
    for name, entries in whole.items():
        assert resumed[name].keys() == entries.keys(), name
        for key, tensor in entries.items():
            assert torch.equal(resumed[name][key], tensor), (name, key)
