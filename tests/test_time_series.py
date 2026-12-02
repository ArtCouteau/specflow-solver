import math
from pathlib import Path

import h5py
import pytest
import torch

from specflow import flows
from specflow.catalogue import (
    Average,
    Diagnostic,
    KineticEnergySpectral,
    ToPhysical,
    Variable,
)
from specflow.decomposition import SerialDecomposition
from specflow.equation import Equation
from specflow.integrators import IFRK4, FixedTimeStep
from specflow.mesh import Mesh
from specflow.outputs import TIME_SERIES_NAME, Outputs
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

VELOCITY = Variable("velocity")
EXPRESSIONS: dict[str, Diagnostic] = {
    "energy": Average(KineticEnergySpectral(VELOCITY)),
    "velocity_physical": ToPhysical(VELOCITY),
}


def make_mesh() -> Mesh:
    return Mesh(POINTS, LENGTH, 1, SerialDecomposition(POINTS, 1))


def velocity_physical(mesh: Mesh, time: float) -> torch.Tensor:
    solution = flows.diffusion_1d_physical(mesh, {1: AMPLITUDE}, VISCOSITY, time)
    return solution.unsqueeze(0)


def exact_energy(time: float) -> float:
    return 0.25 * AMPLITUDE**2 * math.exp(-2 * VISCOSITY * time)


def make_simulation(path: Path) -> Simulation:
    mesh = make_mesh()
    outputs = Outputs(path, INTERVAL, expressions=[EXPRESSIONS])
    term = Diffusion(mesh, "velocity", VISCOSITY, components=(1,))
    equation = Equation("momentum", "velocity", [term])
    return Simulation(mesh, [equation], IFRK4(FixedTimeStep(TIME_STEP)), outputs)


def initial_spectral() -> torch.Tensor:
    mesh = make_mesh()
    return mesh.decomposition.to_spectral(velocity_physical(mesh, 0))


def run(path: Path) -> None:
    make_simulation(path).run({"velocity": initial_spectral()}, END)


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
    run(tmp_path)

    time_series(tmp_path, ["energy"])

    series = read_series(tmp_path)
    assert sorted(series) == ["energy", "step", "time"]
    assert series["time"].tolist() == pytest.approx(TIMES, abs=1e-12)
    assert series["step"].tolist() == STEPS
    exact = torch.tensor([exact_energy(time) for time in TIMES], dtype=torch.float64)
    torch.testing.assert_close(series["energy"], exact, rtol=1e-10, atol=0)


def test_the_time_series_of_a_field_stacks_it_like_a_scalar(tmp_path: Path) -> None:
    run(tmp_path)

    time_series(tmp_path, ["velocity_physical", "energy"])

    series = read_series(tmp_path)
    mesh = make_mesh()
    exact = torch.stack([velocity_physical(mesh, time) for time in TIMES])
    assert sorted(series) == ["energy", "step", "time", "velocity_physical"]
    assert series["velocity_physical"].shape == (len(TIMES), 1, POINTS)
    torch.testing.assert_close(series["velocity_physical"], exact, rtol=0, atol=1e-10)


def test_the_time_series_skips_the_snapshots_a_resumed_run_superseded(
    tmp_path: Path,
) -> None:
    simulation = make_simulation(tmp_path)
    simulation.run({"velocity": initial_spectral()}, END)
    simulation.resume(END + 2 * INTERVAL)
    with h5py.File(tmp_path / "snapshot_000006.h5", "a") as snapshot:
        del snapshot["state"]
    simulation.resume(END + 2 * INTERVAL)

    time_series(tmp_path, ["energy"])

    series = read_series(tmp_path)
    times = [*TIMES, END + INTERVAL, END + 2 * INTERVAL]
    assert series["time"].tolist() == pytest.approx(times, abs=1e-12)
    exact = torch.tensor([exact_energy(time) for time in times], dtype=torch.float64)
    torch.testing.assert_close(series["energy"], exact, rtol=1e-10, atol=0)


def test_a_stacked_diagnostic_keeps_the_attributes_of_its_dataset(
    tmp_path: Path,
) -> None:
    run(tmp_path)
    for path in sorted(tmp_path.glob("snapshot_*.h5")):
        with h5py.File(path, "a") as snapshot:
            snapshot["diagnostics/energy"].attrs["viscosity"] = VISCOSITY

    time_series(tmp_path, ["energy"])

    with h5py.File(tmp_path / TIME_SERIES_NAME, "r") as series:
        assert dict(series["energy"].attrs) == {"viscosity": VISCOSITY}


def test_the_time_series_refuses_to_overwrite_its_file(tmp_path: Path) -> None:
    run(tmp_path)
    (tmp_path / TIME_SERIES_NAME).write_bytes(b"earlier series")

    with pytest.raises(FileExistsError):
        time_series(tmp_path, ["energy"])

    assert (tmp_path / TIME_SERIES_NAME).read_bytes() == b"earlier series"


def test_a_name_absent_from_the_snapshots_raises(tmp_path: Path) -> None:
    run(tmp_path)

    with pytest.raises(ValueError, match="enstrophy"):
        time_series(tmp_path, ["energy", "enstrophy"])

    assert not (tmp_path / TIME_SERIES_NAME).exists()


def test_a_name_absent_from_one_snapshot_raises(tmp_path: Path) -> None:
    run(tmp_path)
    with h5py.File(tmp_path / "snapshot_000002.h5", "a") as snapshot:
        del snapshot["diagnostics/energy"]

    with pytest.raises(ValueError, match="energy"):
        time_series(tmp_path, ["energy"])

    assert not (tmp_path / TIME_SERIES_NAME).exists()
