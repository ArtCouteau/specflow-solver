import math
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

import h5py
import pytest
import torch

from specflow.equation import Equation
from specflow.graph.expressions import Expression
from specflow.integrators import IFRK4, CFLLimiter
from specflow.mesh import Mesh
from specflow.numerics.dealiasing import TwoThirdsProduct
from specflow.numerics.spectral import Project
from specflow.outputs import (
    Outputs,
    TimeSeries,
)
from specflow.physics import flows
from specflow.physics.energetics import DissipationRate, Enstrophy, KineticEnergy
from specflow.simulation import Simulation
from specflow.terms import AdvectionDivergenceFormVector, Diffusion

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "data" / "TGV_Re1600.dat"
OWN_BENCHMARK = ROOT / "data" / "taylor_green_3d_32.dat"
REGENERATE = ROOT / "scripts" / "taylor_green_3d_32.py"
SMAGORINSKY_BENCHMARK = ROOT / "data" / "taylor_green_3d_32_smagorinsky.dat"
REGENERATE_SMAGORINSKY = ROOT / "scripts" / "taylor_green_3d_32_smagorinsky.py"
CARREAU_BENCHMARK = ROOT / "data" / "taylor_green_3d_32_carreau.dat"
REGENERATE_CARREAU = ROOT / "scripts" / "taylor_green_3d_32_carreau.py"
OWN_BENCHMARK_VISCOSITY = 1 / 100
VISCOSITY = 1 / 1600
LENGTH = 2 * math.pi
CFL_TARGET = 0.5
INITIAL_TIME_STEP = 1e-3
DIAGNOSTICS = ("energy", "dissipation_rate", "enstrophy")
END = 10.0
REQUESTS_INTERVAL = 0.02
TIME_SERIES = "time_series"
PEAK_DISSIPATION = 1.28486e-2
PEAK_DISSIPATION_TOLERANCE = 0.03
PEAK_TIME = 8.98
PEAK_TIME_TOLERANCE = 0.2
RESOLVED_END = 7.0
RESOLVED_TOLERANCE = 0.01
HELICITY_ROUND_OFF = 1e-12


@pytest.fixture
def cuda() -> torch.device:
    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA device")
    return torch.device("cuda")


def read_rows(path: Path) -> torch.Tensor:
    rows = [
        [float(value) for value in line.split()]
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.startswith("#")
    ]
    return torch.tensor(rows, dtype=torch.float64)


def read_reference() -> dict[str, torch.Tensor]:
    columns = read_rows(REFERENCE).T
    return {
        "time": columns[0],
        "energy": columns[1],
        "dissipation_rate": columns[3],
        "enstrophy": columns[4],
    }


def make_mesh(points: int, device: torch.device) -> Mesh:
    return Mesh(points, LENGTH, 3, device=device)


def make_equation(mesh: Mesh) -> Equation:
    terms = [
        Diffusion(VISCOSITY),
        AdvectionDivergenceFormVector(
            TwoThirdsProduct, variable="velocity", velocity="velocity"
        ),
    ]
    return Equation("velocity", terms, projection=Project)


def run_taylor_green_3d(
    points: int, end: float, path: Path, device: torch.device
) -> dict[str, torch.Tensor]:
    mesh = make_mesh(points, device)
    velocity_physical = flows.taylor_green_3d_physical(mesh)
    integrator = IFRK4(INITIAL_TIME_STEP, [CFLLimiter("velocity", CFL_TARGET)])
    simulation = Simulation(mesh, [make_equation(mesh)], integrator)
    velocity = simulation.state["velocity"]
    requests: dict[str, Expression] = {
        "energy": KineticEnergy(velocity),
        "dissipation_rate": DissipationRate(velocity, VISCOSITY),
        "enstrophy": Enstrophy(velocity),
    }
    time_series = {TIME_SERIES: TimeSeries(requests, REQUESTS_INTERVAL)}
    outputs = Outputs(path, END, time_series)

    initial = {"velocity": mesh.decomposition.to_spectral(velocity_physical)}
    simulation.run(initial, end, outputs)

    with h5py.File(path / f"{TIME_SERIES}.h5", "r") as series:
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


def read_columns(path: Path) -> dict[str, torch.Tensor]:
    names = path.read_text(encoding="utf-8").splitlines()[3].split()[1:]
    rows = read_rows(path)
    return {name: rows[:, index] for index, name in enumerate(names)}


def assert_reproduces(output: Path, benchmark: Path) -> None:
    columns, expected = read_columns(output), read_columns(benchmark)
    assert columns.keys() == expected.keys()
    assert torch.equal(columns["step"], expected["step"])
    for name in columns.keys() - {"step", "helicity"}:
        torch.testing.assert_close(columns[name], expected[name], rtol=1e-10, atol=0)
    bound = 2 * torch.sqrt(columns["energy"] * columns["enstrophy"])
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

    subprocess.run([sys.executable, str(REGENERATE), str(output)], check=True)

    rows = read_rows(output)
    initial = rows[0, 2:5].tolist()
    closed_forms = [1 / 8, 3 / 8, 0.75 * OWN_BENCHMARK_VISCOSITY]
    assert initial == pytest.approx(closed_forms, rel=1e-12)
    assert_reproduces(output, OWN_BENCHMARK)
    assert_rate_is_minus_the_total_dissipation(OWN_BENCHMARK, None)


def test_the_32_run_with_smagorinsky_reproduces_its_benchmark(tmp_path: Path) -> None:
    output = tmp_path / SMAGORINSKY_BENCHMARK.name

    subprocess.run(
        [sys.executable, str(REGENERATE_SMAGORINSKY), str(output)], check=True
    )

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

    subprocess.run([sys.executable, str(REGENERATE_CARREAU), str(output)], check=True)

    assert_reproduces(output, CARREAU_BENCHMARK)
    assert_rate_is_minus_the_total_dissipation(
        CARREAU_BENCHMARK, "resolved_dissipation_rate"
    )


@pytest.mark.gpu
@pytest.mark.parametrize("points", [64, 128, 256])
def test_the_dissipation_converges_to_the_reference(
    points: int,
    cuda: torch.device,
    tmp_path: Path,
    record_property: Callable[[str, object], None],
) -> None:
    series = run_taylor_green_3d(points, END, tmp_path, cuda)

    time, dissipation = series["time"], series["dissipation_rate"]
    peak_time, peak_dissipation = peak(time, dissipation)
    record_property("peak_time_error", peak_time - PEAK_TIME)
    record_property("peak_dissipation_error", peak_dissipation - PEAK_DISSIPATION)
    record_property("resolved_error", resolved_error(time, dissipation))
    if points == 256:
        assert_matches_reference_curve(time, dissipation)
        assert_matches_reference_peak(time, dissipation)
