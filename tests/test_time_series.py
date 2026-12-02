import math
from collections.abc import Iterable
from pathlib import Path

import h5py
import pytest
import torch

from specflow import flows
from specflow.decomposition import SerialDecomposition
from specflow.equation import Equation
from specflow.integrators import IFRK4, FixedTimeStep
from specflow.mesh import Mesh
from specflow.outputs import TIME_SERIES_NAME, Outputs, snapshots
from specflow.processing import diagnostics
from specflow.processing.time_series import time_series
from specflow.simulation import Simulation
from specflow.terms import Diffusion

POINTS = 16
LENGTH = 2 * math.pi
VISCOSITY = 0.5
AMPLITUDE = 0.75
TIME_STEP = 0.05
INTERVAL = 0.25
END = 1.0
TIMES = [0.0, 0.25, 0.5, 0.75, 1.0]
STEPS = [0, 5, 10, 15, 20]


def make_mesh() -> Mesh:
    return Mesh(POINTS, LENGTH, 1, SerialDecomposition(POINTS, 1))


def velocity_physical(mesh: Mesh, time: float) -> torch.Tensor:
    solution = flows.diffusion_1d_physical(mesh, {1: AMPLITUDE}, VISCOSITY, time)
    return solution.unsqueeze(0)


def exact_energy(time: float) -> float:
    return 0.25 * AMPLITUDE**2 * math.exp(-2 * VISCOSITY * time)


def make_simulation(mesh: Mesh, path: Path) -> Simulation:
    term = Diffusion(mesh, "velocity", VISCOSITY, components=(1,))
    equation = Equation("momentum", "velocity", [term])
    return Simulation(
        mesh, [equation], IFRK4(FixedTimeStep(TIME_STEP)), Outputs(path, INTERVAL)
    )


def run(path: Path, resumed_end: float | None = None) -> Mesh:
    mesh = make_mesh()
    initial_spectral = mesh.decomposition.to_spectral(velocity_physical(mesh, 0))
    simulation = make_simulation(mesh, path)
    simulation.run({"velocity": initial_spectral}, END)
    if resumed_end is not None:
        simulation.resume(resumed_end)
    return mesh


def process(path: Path, mesh: Mesh, indices: Iterable[int] | None = None) -> None:
    for snapshot in snapshots(path, mesh, indices):
        velocity_spectral = snapshot.state["velocity"]
        snapshot.write(
            "kinetic_energy", diagnostics.kinetic_energy(mesh, velocity_spectral)
        )
        slice_physical = mesh.decomposition.to_physical(velocity_spectral)
        snapshot.write("velocity_physical", slice_physical)
        snapshot.write("velocity_profile_physical", slice_physical[0])


def run_and_process(path: Path) -> Mesh:
    mesh = run(path)
    process(path, mesh)
    return mesh


def read_series(directory: Path) -> dict[str, torch.Tensor]:
    with h5py.File(directory / TIME_SERIES_NAME, "r") as series:
        columns: dict[str, torch.Tensor] = {}
        for name in series:
            dataset = series[name]
            assert isinstance(dataset, h5py.Dataset)
            columns[str(name)] = torch.as_tensor(dataset[()])
        return columns


def test_the_time_series_of_a_scalar_holds_one_row_per_snapshot(
    tmp_path: Path,
) -> None:
    run_and_process(tmp_path)

    time_series(tmp_path, ["kinetic_energy"])

    series = read_series(tmp_path)
    assert sorted(series) == ["kinetic_energy", "step", "time"]
    assert series["time"].tolist() == pytest.approx(TIMES, abs=1e-12)
    assert series["step"].tolist() == STEPS
    exact = torch.tensor([exact_energy(time) for time in TIMES], dtype=torch.float64)
    torch.testing.assert_close(series["kinetic_energy"], exact, rtol=1e-10, atol=0)


def test_the_time_series_of_a_profile_and_a_slice_stacks_them_like_a_scalar(
    tmp_path: Path,
) -> None:
    mesh = run_and_process(tmp_path)

    time_series(tmp_path, ["velocity_physical", "velocity_profile_physical"])

    series = read_series(tmp_path)
    assert sorted(series) == [
        "step",
        "time",
        "velocity_physical",
        "velocity_profile_physical",
    ]
    assert series["step"].tolist() == STEPS
    exact = torch.stack([velocity_physical(mesh, time) for time in TIMES])
    assert series["velocity_physical"].shape == (len(TIMES), 1, POINTS)
    torch.testing.assert_close(series["velocity_physical"], exact, rtol=0, atol=1e-10)
    torch.testing.assert_close(
        series["velocity_profile_physical"], exact[:, 0], rtol=0, atol=1e-10
    )


def test_the_time_series_of_a_resumed_run_holds_its_rows_in_time_order(
    tmp_path: Path,
) -> None:
    mesh = run(tmp_path, END + 2 * INTERVAL)
    process(tmp_path, mesh)

    time_series(tmp_path, ["kinetic_energy"])

    series = read_series(tmp_path)
    times = [*TIMES, END + INTERVAL, END + 2 * INTERVAL]
    assert series["time"].tolist() == pytest.approx(times, abs=1e-12)
    assert series["step"].tolist() == [*STEPS, 25, 30]
    exact = torch.tensor([exact_energy(time) for time in times], dtype=torch.float64)
    torch.testing.assert_close(series["kinetic_energy"], exact, rtol=1e-10, atol=0)


def test_a_stacked_diagnostic_keeps_the_attributes_of_its_dataset(
    tmp_path: Path,
) -> None:
    run_and_process(tmp_path)
    with h5py.File(tmp_path / "snapshot_000000.h5", "r") as snapshot:
        expected = dict(snapshot["diagnostics/kinetic_energy"].attrs)

    time_series(tmp_path, ["kinetic_energy"])

    with h5py.File(tmp_path / TIME_SERIES_NAME, "r") as series:
        assert dict(series["kinetic_energy"].attrs) == expected
    assert "commit" in expected


def test_the_time_series_refuses_to_overwrite_its_file(tmp_path: Path) -> None:
    run_and_process(tmp_path)
    (tmp_path / TIME_SERIES_NAME).write_bytes(b"earlier series")

    with pytest.raises(FileExistsError):
        time_series(tmp_path, ["kinetic_energy"])

    assert (tmp_path / TIME_SERIES_NAME).read_bytes() == b"earlier series"


def test_a_name_absent_from_the_snapshots_raises(tmp_path: Path) -> None:
    run_and_process(tmp_path)

    with pytest.raises(ValueError, match="enstrophy"):
        time_series(tmp_path, ["kinetic_energy", "enstrophy"])

    assert not (tmp_path / TIME_SERIES_NAME).exists()


def test_a_name_absent_from_one_snapshot_raises(tmp_path: Path) -> None:
    mesh = run(tmp_path, END + INTERVAL)
    process(tmp_path, mesh, range(len(TIMES)))

    with pytest.raises(ValueError, match="snapshot_000005.*kinetic_energy"):
        time_series(tmp_path, ["kinetic_energy"])

    assert not (tmp_path / TIME_SERIES_NAME).exists()


def test_a_directory_without_snapshots_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="no snapshot"):
        time_series(tmp_path, ["kinetic_energy"])

    assert not (tmp_path / TIME_SERIES_NAME).exists()
