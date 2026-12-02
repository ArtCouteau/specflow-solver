import logging
import math
import os
import shutil
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import override

import h5py
import pytest
import torch

import specflow
from specflow import flows
from specflow.catalogue import (
    Average,
    Context,
    Diagnostic,
    KineticEnergyPhysical,
    Scalar,
    Time,
    Variable,
)
from specflow.decomposition import SerialDecomposition
from specflow.equation import Equation
from specflow.integrators import IFRK4, FixedTimeStep
from specflow.mesh import Mesh
from specflow.outputs import Outputs, load_snapshot
from specflow.processing import diagnostics, spectra
from specflow.processing.spectra import Shells
from specflow.simulation import Simulation
from specflow.terms import Diffusion, State

POINTS = 16
LENGTH = 2 * math.pi
VISCOSITY = 0.5
AMPLITUDES = {1: 1.0, 2: -0.5, 3: 0.25}
TIME_STEP = 0.1
INTERVAL = 0.25


def make_mesh() -> Mesh:
    return Mesh(POINTS, LENGTH, 1, SerialDecomposition(POINTS, 1))


def exact_spectral(mesh: Mesh, time: float) -> torch.Tensor:
    solution_physical = flows.diffusion_1d_physical(mesh, AMPLITUDES, VISCOSITY, time)
    return mesh.decomposition.to_spectral(solution_physical.unsqueeze(0))


def exact_energy(time: float) -> float:
    return sum(
        0.25 * amplitude**2 * math.exp(-2 * VISCOSITY * integer**2 * time)
        for integer, amplitude in AMPLITUDES.items()
    )


def exact_dissipation(time: float) -> float:
    return sum(
        0.5
        * VISCOSITY
        * (integer * amplitude) ** 2
        * math.exp(-2 * VISCOSITY * integer**2 * time)
        for integer, amplitude in AMPLITUDES.items()
    )


def energy_outputs(mesh: Mesh, path: Path, diagnostics_interval: int = 1) -> Outputs:
    def energy(state: State, time: float) -> torch.Tensor:
        return diagnostics.kinetic_energy(mesh, state["velocity"])

    def dissipation(state: State, time: float) -> torch.Tensor:
        return diagnostics.dissipation(mesh, state["velocity"], VISCOSITY)

    named = {"energy": energy, "dissipation": dissipation}
    return Outputs(
        path, INTERVAL, named, diagnostics_interval, state_in_every_snapshot=True
    )


def make_simulation(mesh: Mesh, outputs: Outputs) -> Simulation:
    equation = Equation(
        "momentum",
        "velocity",
        [Diffusion(mesh, "velocity", VISCOSITY, components=(1,))],
    )
    return Simulation(mesh, [equation], IFRK4(FixedTimeStep(TIME_STEP)), outputs)


def read_dataset(file: h5py.File, name: str) -> torch.Tensor:
    dataset = file[name]
    assert isinstance(dataset, h5py.Dataset)
    return torch.from_numpy(dataset[()])


def group(file: h5py.File, name: str) -> h5py.Group:
    entry = file[name]
    assert isinstance(entry, h5py.Group)
    return entry


def read_time_series(directory: Path) -> dict[str, torch.Tensor]:
    with h5py.File(directory / "time_series.h5", "r") as series:
        return {str(name): read_dataset(series, str(name)) for name in series}


def snapshot_paths(directory: Path) -> list[Path]:
    return sorted(directory.glob("snapshot_*.h5"))


def test_snapshots_sit_at_exact_output_times_with_their_metadata(
    tmp_path: Path,
) -> None:
    mesh = make_mesh()
    outputs = Outputs(tmp_path, INTERVAL, state_in_every_snapshot=True)

    make_simulation(mesh, outputs).run({"velocity": exact_spectral(mesh, 0.0)}, 1)

    paths = snapshot_paths(tmp_path)
    assert [path.name for path in paths] == [
        f"snapshot_{index:06d}.h5" for index in range(5)
    ]
    for index, path in enumerate(paths):
        with h5py.File(path, "r") as snapshot:
            assert snapshot.attrs["time"] == index * INTERVAL
            assert snapshot.attrs["step"] == 3 * index
            assert "start" not in snapshot.attrs
            assert snapshot.attrs["time_step"] == TIME_STEP
            assert snapshot.attrs["points"] == POINTS
            assert snapshot.attrs["length"] == LENGTH
            assert snapshot.attrs["dimension"] == 1
            assert snapshot.attrs["dtype"] == "float64"
            assert isinstance(snapshot.attrs["commit"], str)
            stored = read_dataset(snapshot, "state/momentum/velocity")
        expected = exact_spectral(mesh, index * INTERVAL)
        assert (stored - expected).abs().max().item() <= 1e-14


def test_a_snapshot_stores_each_variable_under_its_equation(tmp_path: Path) -> None:
    mesh = make_mesh()
    equations = [
        Equation(
            "momentum",
            "velocity",
            [Diffusion(mesh, "velocity", VISCOSITY, components=(1,))],
        ),
        Equation("transport", "scalar", [Diffusion(mesh, "scalar", VISCOSITY)]),
    ]
    simulation = Simulation(
        mesh, equations, IFRK4(FixedTimeStep(TIME_STEP)), Outputs(tmp_path, 1.0)
    )
    initial = {
        "velocity": exact_spectral(mesh, 0),
        "scalar": exact_spectral(mesh, 0)[0],
    }

    final = simulation.run(initial, 0.5)

    path = tmp_path / "snapshot_000001.h5"
    with h5py.File(path, "r") as snapshot:
        layout = {
            equation: sorted(map(str, group(snapshot, f"state/{equation}")))
            for equation in map(str, group(snapshot, "state"))
        }
        scalar = read_dataset(snapshot, "state/transport/scalar")
    assert layout == {"momentum": ["velocity"], "transport": ["scalar"]}
    assert torch.equal(scalar, final["scalar"])
    loaded = load_snapshot(path, mesh)
    assert sorted(loaded.state) == ["scalar", "velocity"]
    assert loaded.equations == {"velocity": "momentum", "scalar": "transport"}
    for variable, tensor in final.items():
        assert torch.equal(loaded.state[variable], tensor)


def test_a_run_ending_between_output_times_writes_a_snapshot_at_its_end(
    tmp_path: Path,
) -> None:
    mesh = make_mesh()
    outputs = Outputs(tmp_path, INTERVAL, state_in_every_snapshot=True)

    make_simulation(mesh, outputs).run({"velocity": exact_spectral(mesh, 0)}, 0.6)

    times = [load_snapshot(path, mesh).time for path in snapshot_paths(tmp_path)]
    assert times == [0.0, 0.25, 0.5, 0.6]


def test_a_run_ending_within_the_landing_tolerance_writes_a_snapshot_at_time_0(
    tmp_path: Path,
) -> None:
    mesh = make_mesh()
    outputs = Outputs(tmp_path, INTERVAL, state_in_every_snapshot=True)

    make_simulation(mesh, outputs).run({"velocity": exact_spectral(mesh, 0)}, 1e-12)

    times = [load_snapshot(path, mesh).time for path in snapshot_paths(tmp_path)]
    assert times == [0.0, 1e-12]


def test_the_time_series_holds_the_diagnostics_every_n_steps(tmp_path: Path) -> None:
    mesh = make_mesh()
    outputs = energy_outputs(mesh, tmp_path, diagnostics_interval=2)

    make_simulation(mesh, outputs).run({"velocity": exact_spectral(mesh, 0)}, 1)

    assert sorted(
        path.name for path in tmp_path.glob("*.h5") if "snapshot" not in path.name
    ) == ["time_series.h5"]
    with h5py.File(tmp_path / "time_series.h5", "r") as series:
        steps = read_dataset(series, "step").tolist()
        times = read_dataset(series, "time").tolist()
        energy = read_dataset(series, "energy").tolist()
        dissipation = read_dataset(series, "dissipation").tolist()
    assert steps == list(range(0, 13, 2))
    assert times == pytest.approx([0, 0.2, 0.35, 0.5, 0.7, 0.85, 1.0], abs=1e-14)
    assert energy == pytest.approx([exact_energy(t) for t in times], rel=1e-12)
    assert dissipation == pytest.approx(
        [exact_dissipation(t) for t in times], rel=1e-12
    )


def test_a_diagnostic_returning_a_view_of_the_state_keeps_its_value(
    tmp_path: Path,
) -> None:
    mesh = make_mesh()

    def first_mode(state: State, time: float) -> torch.Tensor:
        return state["velocity"][..., 1].imag

    outputs = Outputs(tmp_path, INTERVAL, {"first mode": first_mode})

    make_simulation(mesh, outputs).run({"velocity": exact_spectral(mesh, 0)}, 1)

    series = read_time_series(tmp_path)
    expected = [exact_spectral(mesh, t)[..., 1].imag for t in series["time"].tolist()]
    assert (series["first mode"] - torch.stack(expected)).abs().max().item() <= 1e-14


def test_a_snapshot_of_another_mesh_raises(tmp_path: Path) -> None:
    mesh = make_mesh()
    make_simulation(mesh, Outputs(tmp_path, INTERVAL)).run(
        {"velocity": exact_spectral(mesh, 0)}, 0
    )
    other = Mesh(POINTS, 1.0, 1, SerialDecomposition(POINTS, 1))

    with pytest.raises(ValueError, match="length"):
        load_snapshot(tmp_path / "snapshot_000000.h5", other)


def test_a_fresh_run_refuses_a_directory_holding_snapshots(tmp_path: Path) -> None:
    mesh = make_mesh()
    initial = {"velocity": exact_spectral(mesh, 0)}
    make_simulation(mesh, Outputs(tmp_path, INTERVAL)).run(initial, 0.5)
    before = {path.name: path.read_bytes() for path in tmp_path.iterdir()}

    with pytest.raises(FileExistsError, match="snapshots"):
        make_simulation(mesh, Outputs(tmp_path, INTERVAL)).run(initial, 0.5)

    assert {path.name: path.read_bytes() for path in tmp_path.iterdir()} == before


def test_files_named_like_snapshots_without_an_index_are_ignored(
    tmp_path: Path,
) -> None:
    mesh = make_mesh()
    for name in ("snapshot_backup.h5", "snapshot_.h5", "snapshot_1a.h5"):
        (tmp_path / name).write_bytes(b"not a snapshot")
    outputs = Outputs(tmp_path, INTERVAL)

    make_simulation(mesh, outputs).run({"velocity": exact_spectral(mesh, 0)}, 1)

    assert outputs.latest_snapshot(mesh).time == 1
    assert (tmp_path / "snapshot_backup.h5").read_bytes() == b"not a snapshot"


def test_a_fresh_run_never_overwrites_a_time_series(tmp_path: Path) -> None:
    mesh = make_mesh()
    (tmp_path / "time_series.h5").write_bytes(b"precious")

    with pytest.raises(FileExistsError):
        make_simulation(mesh, Outputs(tmp_path, INTERVAL)).run(
            {"velocity": exact_spectral(mesh, 0)}, 1
        )

    assert (tmp_path / "time_series.h5").read_bytes() == b"precious"


def test_resume_continues_numbering_and_time_series(tmp_path: Path) -> None:
    mesh = make_mesh()
    initial = {"velocity": exact_spectral(mesh, 0)}
    make_simulation(mesh, energy_outputs(mesh, tmp_path / "whole")).run(initial, 1)
    make_simulation(mesh, energy_outputs(mesh, tmp_path / "split")).run(initial, 0.5)

    final = make_simulation(mesh, energy_outputs(mesh, tmp_path / "split")).resume(1)

    whole = [load_snapshot(p, mesh) for p in snapshot_paths(tmp_path / "whole")]
    split = [load_snapshot(p, mesh) for p in snapshot_paths(tmp_path / "split")]
    assert [(s.time, s.step) for s in split] == [(s.time, s.step) for s in whole]
    assert torch.equal(final["velocity"], whole[-1].state["velocity"])
    whole_series = read_time_series(tmp_path / "whole")
    split_series = read_time_series(tmp_path / "split")
    assert whole_series.keys() == split_series.keys()
    for name, column in whole_series.items():
        assert torch.equal(split_series[name], column)


def test_resume_lands_on_the_uninterrupted_output_times_of_an_inexact_interval(
    tmp_path: Path,
) -> None:
    mesh = make_mesh()
    interval = 1.3
    initial = {"velocity": exact_spectral(mesh, 0)}
    make_simulation(
        mesh, Outputs(tmp_path / "whole", interval, state_in_every_snapshot=True)
    ).run(initial, 8)
    make_simulation(
        mesh, Outputs(tmp_path / "split", interval, state_in_every_snapshot=True)
    ).run(initial, interval)

    final = make_simulation(
        mesh, Outputs(tmp_path / "split", interval, state_in_every_snapshot=True)
    ).resume(8)

    whole = [load_snapshot(p, mesh) for p in snapshot_paths(tmp_path / "whole")]
    split = [load_snapshot(p, mesh) for p in snapshot_paths(tmp_path / "split")]
    assert [s.time for s in whole] == [index * interval for index in range(7)] + [8]
    assert [(s.time, s.step) for s in split] == [(s.time, s.step) for s in whole]
    assert all(not hasattr(s, "start") for s in split)
    assert torch.equal(final["velocity"], whole[-1].state["velocity"])


def test_resume_after_an_end_between_output_times_lands_on_multiples_of_the_interval(
    tmp_path: Path,
) -> None:
    mesh = make_mesh()
    initial = {"velocity": exact_spectral(mesh, 0)}
    make_simulation(
        mesh, Outputs(tmp_path, INTERVAL, state_in_every_snapshot=True)
    ).run(initial, 0.6)

    make_simulation(
        mesh, Outputs(tmp_path, INTERVAL, state_in_every_snapshot=True)
    ).resume(1)

    times = [load_snapshot(path, mesh).time for path in snapshot_paths(tmp_path)]
    assert times == [0.0, 0.25, 0.5, 0.6, 0.75, 1.0]


def spectrum_outputs(mesh: Mesh, path: Path) -> Outputs:
    shells = Shells(mesh)

    def energy(state: State, time: float) -> torch.Tensor:
        return diagnostics.kinetic_energy(mesh, state["velocity"])

    def spectrum(state: State, time: float) -> torch.Tensor:
        return spectra.energy_spectrum(shells, state["velocity"])

    named = {"energy": energy}
    return Outputs(
        path,
        INTERVAL,
        named,
        sampled={"spectrum": spectrum},
        state_in_every_snapshot=True,
    )


def exact_spectrum(time: float) -> list[float]:
    spectrum = [0.0] * (POINTS // 2 + 1)
    for integer, amplitude in AMPLITUDES.items():
        decay = math.exp(-2 * VISCOSITY * integer**2 * time)
        spectrum[integer] = 0.25 * amplitude**2 * decay
    return spectrum


def test_each_snapshot_holds_its_sampled_diagnostics_and_shells(
    tmp_path: Path,
) -> None:
    mesh = make_mesh()
    shells = Shells(mesh)

    make_simulation(mesh, spectrum_outputs(mesh, tmp_path)).run(
        {"velocity": exact_spectral(mesh, 0)}, 1
    )

    paths = snapshot_paths(tmp_path)
    assert len(paths) == 5
    for index, path in enumerate(paths):
        with h5py.File(path, "r") as snapshot:
            spectrum = read_dataset(snapshot, "diagnostics/spectrum")
            wavenumbers = read_dataset(snapshot, "shells/wavenumbers")
            counts = read_dataset(snapshot, "shells/counts")
            assert sorted(snapshot) == ["diagnostics", "shells", "state"]
        assert spectrum.tolist() == pytest.approx(
            exact_spectrum(index * INTERVAL), abs=1e-14
        )
        assert torch.equal(wavenumbers, shells.wavenumbers)
        assert torch.equal(counts, shells.counts)
        assert counts.sum().item() == POINTS
    assert "spectrum" not in read_time_series(tmp_path)


def test_a_snapshot_without_sampled_diagnostics_holds_the_state_alone(
    tmp_path: Path,
) -> None:
    mesh = make_mesh()

    make_simulation(mesh, energy_outputs(mesh, tmp_path)).run(
        {"velocity": exact_spectral(mesh, 0)}, 0
    )

    with h5py.File(tmp_path / "snapshot_000000.h5", "r") as snapshot:
        assert list(snapshot) == ["state"]


def test_resume_keeps_the_sampled_diagnostics_of_a_whole_run(tmp_path: Path) -> None:
    mesh = make_mesh()
    initial = {"velocity": exact_spectral(mesh, 0)}
    make_simulation(mesh, spectrum_outputs(mesh, tmp_path / "whole")).run(initial, 1)
    make_simulation(mesh, spectrum_outputs(mesh, tmp_path / "split")).run(initial, 0.5)

    make_simulation(mesh, spectrum_outputs(mesh, tmp_path / "split")).resume(1)

    for whole, split in zip(
        snapshot_paths(tmp_path / "whole"),
        snapshot_paths(tmp_path / "split"),
        strict=True,
    ):
        with h5py.File(whole, "r") as first, h5py.File(split, "r") as second:
            for name in ("diagnostics/spectrum", "shells/wavenumbers", "shells/counts"):
                assert torch.equal(
                    read_dataset(first, name), read_dataset(second, name)
                )


@pytest.mark.parametrize("names", [(), ("spectrum", "other")])
def test_resume_with_other_sampled_diagnostics_raises(
    tmp_path: Path, names: tuple[str, ...]
) -> None:
    mesh = make_mesh()
    outputs = spectrum_outputs(mesh, tmp_path)
    make_simulation(mesh, outputs).run({"velocity": exact_spectral(mesh, 0)}, 0.5)
    spectrum = outputs.sampled["spectrum"]
    other = Outputs(
        tmp_path,
        INTERVAL,
        outputs.diagnostics,
        sampled={name: spectrum for name in names},
    )

    with pytest.raises(ValueError, match="sampled diagnostics"):
        make_simulation(mesh, other).resume(1)


def test_a_non_finite_sampled_diagnostic_raises_with_its_step_and_time(
    tmp_path: Path,
) -> None:
    mesh = make_mesh()

    def blowing_up(state: State, time: float) -> torch.Tensor:
        return torch.tensor([1.0, math.inf if time > 0.3 else 1.0])

    outputs = Outputs(tmp_path, INTERVAL, sampled={"blowing up": blowing_up})

    with pytest.raises(FloatingPointError, match="'blowing up'.*step 6, time 0.5"):
        make_simulation(mesh, outputs).run({"velocity": exact_spectral(mesh, 0)}, 1)

    assert [path.name for path in snapshot_paths(tmp_path)] == [
        "snapshot_000000.h5",
        "snapshot_000001.h5",
    ]
    assert read_time_series(tmp_path)["step"].tolist() == list(range(4))


@dataclass(frozen=True)
class FailingGatherDecomposition(SerialDecomposition):
    failing_call: int
    calls: list[int] = field(default_factory=list[int])

    @override
    def gather(self, field_spectral: torch.Tensor) -> torch.Tensor:
        self.calls.append(len(self.calls))
        if len(self.calls) == self.failing_call:
            raise OSError("gather failed")
        return field_spectral


def test_resume_after_a_failed_output_time_continues_the_time_series(
    tmp_path: Path,
) -> None:
    mesh = make_mesh()
    initial = {"velocity": exact_spectral(mesh, 0)}
    make_simulation(mesh, energy_outputs(mesh, tmp_path / "whole")).run(initial, 1)
    failing = Mesh(POINTS, LENGTH, 1, FailingGatherDecomposition(POINTS, 1, 3))
    with pytest.raises(OSError, match="gather failed"):
        make_simulation(failing, energy_outputs(failing, tmp_path / "split")).run(
            initial, 1
        )

    make_simulation(mesh, energy_outputs(mesh, tmp_path / "split")).resume(1)

    whole_series = read_time_series(tmp_path / "whole")
    split_series = read_time_series(tmp_path / "split")
    for name, column in whole_series.items():
        assert torch.equal(split_series[name], column)


def test_resume_with_time_series_rows_past_the_latest_snapshot_raises(
    tmp_path: Path,
) -> None:
    mesh = make_mesh()
    make_simulation(mesh, energy_outputs(mesh, tmp_path)).run(
        {"velocity": exact_spectral(mesh, 0)}, 0.5
    )
    with h5py.File(tmp_path / "time_series.h5", "r+") as series:
        for name in series:
            dataset = series[name]
            assert isinstance(dataset, h5py.Dataset)
            dataset.resize(dataset.shape[0] + 1, axis=0)
            dataset[-1] = 7 if name == "step" else 0.0
    with pytest.raises(ValueError, match="step 7"):
        make_simulation(mesh, energy_outputs(mesh, tmp_path)).resume(1)


def test_resume_after_a_run_failing_to_create_a_snapshot_raises(
    tmp_path: Path,
) -> None:
    mesh = make_mesh()
    blocking = tmp_path / "snapshot_000002.h5"

    def block_the_third_snapshot(state: State, time: float) -> torch.Tensor:
        if time > INTERVAL:
            blocking.touch()
        return torch.zeros(())

    def zero(state: State, time: float) -> torch.Tensor:
        return torch.zeros(())

    outputs = Outputs(
        tmp_path,
        INTERVAL,
        {"block": block_the_third_snapshot},
        state_in_every_snapshot=True,
    )
    with pytest.raises(FileExistsError):
        make_simulation(mesh, outputs).run({"velocity": exact_spectral(mesh, 0)}, 1)
    blocking.unlink()

    resumed = Outputs(tmp_path, INTERVAL, {"block": zero}, state_in_every_snapshot=True)
    with pytest.raises(ValueError, match="step 6"):
        make_simulation(mesh, resumed).resume(1)


def test_a_run_failing_before_its_first_snapshot_leaves_the_directory_fresh(
    tmp_path: Path,
) -> None:
    mesh = make_mesh()
    initial = {"velocity": exact_spectral(mesh, 0)}

    def not_a_number(state: State, time: float) -> torch.Tensor:
        return torch.tensor(math.nan)

    with pytest.raises(FloatingPointError):
        make_simulation(mesh, Outputs(tmp_path, INTERVAL, {"nan": not_a_number})).run(
            initial, 1
        )
    assert list(tmp_path.iterdir()) == []

    make_simulation(mesh, energy_outputs(mesh, tmp_path)).run(initial, 1)

    assert len(snapshot_paths(tmp_path)) == 5


def test_resume_from_a_directory_without_snapshots_raises(tmp_path: Path) -> None:
    mesh = make_mesh()

    with pytest.raises(FileNotFoundError, match="no snapshot"):
        make_simulation(mesh, Outputs(tmp_path, INTERVAL)).resume(1)

    assert list(tmp_path.iterdir()) == []


def test_resume_without_outputs_raises() -> None:
    mesh = make_mesh()
    equation = Equation(
        "momentum",
        "velocity",
        [Diffusion(mesh, "velocity", VISCOSITY, components=(1,))],
    )
    simulation = Simulation(mesh, [equation], IFRK4(FixedTimeStep(TIME_STEP)))

    with pytest.raises(ValueError, match="outputs"):
        simulation.resume(1)


def test_resume_to_an_end_before_the_latest_snapshot_raises(tmp_path: Path) -> None:
    mesh = make_mesh()
    initial = {"velocity": exact_spectral(mesh, 0)}
    make_simulation(mesh, Outputs(tmp_path, INTERVAL)).run(initial, 0.5)

    with pytest.raises(ValueError, match="end 0.25 is before 0.5"):
        make_simulation(mesh, Outputs(tmp_path, INTERVAL)).resume(0.25)

    assert len(snapshot_paths(tmp_path)) == 3


def test_resume_with_a_renamed_equation_raises(tmp_path: Path) -> None:
    mesh = make_mesh()
    initial = {"velocity": exact_spectral(mesh, 0)}
    make_simulation(mesh, Outputs(tmp_path, INTERVAL)).run(initial, 0.5)
    before = {path.name: path.read_bytes() for path in tmp_path.iterdir()}
    equation = Equation(
        "navier_stokes",
        "velocity",
        [Diffusion(mesh, "velocity", VISCOSITY, components=(1,))],
    )
    outputs = Outputs(tmp_path, INTERVAL)
    simulation = Simulation(mesh, [equation], IFRK4(FixedTimeStep(TIME_STEP)), outputs)

    with pytest.raises(ValueError, match="'velocity'.*'momentum'.*'navier_stokes'"):
        simulation.resume(1)

    assert {path.name: path.read_bytes() for path in tmp_path.iterdir()} == before


def test_resume_with_other_diagnostics_raises(tmp_path: Path) -> None:
    mesh = make_mesh()
    make_simulation(mesh, energy_outputs(mesh, tmp_path)).run(
        {"velocity": exact_spectral(mesh, 0)}, 0.5
    )
    with pytest.raises(ValueError, match="diagnostics"):
        make_simulation(mesh, Outputs(tmp_path, INTERVAL)).resume(1)


def test_a_non_finite_diagnostic_raises_with_its_step_and_time(
    tmp_path: Path,
) -> None:
    mesh = make_mesh()

    def blowing_up(state: State, time: float) -> torch.Tensor:
        return torch.tensor(math.nan if time > 0.3 else 1.0)

    outputs = Outputs(tmp_path, INTERVAL, {"blowing up": blowing_up})

    with pytest.raises(FloatingPointError, match="'blowing up'.*step 4, time 0.35"):
        make_simulation(mesh, outputs).run({"velocity": exact_spectral(mesh, 0)}, 1)


def test_one_info_line_per_output_time(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    mesh = make_mesh()
    simulation = make_simulation(mesh, Outputs(tmp_path, INTERVAL))

    with caplog.at_level(logging.DEBUG, logger="specflow"):
        simulation.run({"velocity": exact_spectral(mesh, 0)}, 1)

    info = [r for r in caplog.records if r.levelno == logging.INFO]
    assert [r.name for r in info] == 5 * ["specflow.simulation"]
    assert [r.getMessage().split(",")[0] for r in info] == [
        f"step {step}" for step in range(0, 13, 3)
    ]


def test_each_debug_line_holds_the_time_step_taken(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    mesh = make_mesh()
    simulation = make_simulation(mesh, Outputs(tmp_path, INTERVAL))

    with caplog.at_level(logging.DEBUG, logger="specflow"):
        simulation.run({"velocity": exact_spectral(mesh, 0)}, 0.5)

    debug = [r.getMessage() for r in caplog.records if r.levelno == logging.DEBUG]
    assert [message.split("time_step ")[1] for message in debug] == 2 * [
        "0.1",
        "0.1",
        "0.05",
    ]


def test_the_library_never_configures_logging(tmp_path: Path) -> None:
    mesh = make_mesh()

    make_simulation(mesh, Outputs(tmp_path, INTERVAL)).run(
        {"velocity": exact_spectral(mesh, 0)}, 1
    )

    for name in ("specflow", "specflow.simulation", "specflow.outputs"):
        logger = logging.getLogger(name)
        assert (logger.handlers, logger.level) == ([], logging.NOTSET)


def commit_of(path: Path, mesh: Mesh) -> str:
    with h5py.File(path, "r") as snapshot:
        commit = snapshot.attrs["commit"]
    assert isinstance(commit, str)
    return commit


def test_the_code_commit_is_stored_in_a_git_checkout(tmp_path: Path) -> None:
    mesh = make_mesh()
    head = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=Path(__file__).parent,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()

    make_simulation(mesh, Outputs(tmp_path, INTERVAL)).run(
        {"velocity": exact_spectral(mesh, 0)}, 0
    )

    assert commit_of(tmp_path / "snapshot_000000.h5", mesh) == head


def test_the_code_commit_is_empty_without_git(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mesh = make_mesh()
    monkeypatch.setenv("PATH", "")

    make_simulation(mesh, Outputs(tmp_path, INTERVAL)).run(
        {"velocity": exact_spectral(mesh, 0)}, 0
    )

    assert commit_of(tmp_path / "snapshot_000000.h5", mesh) == ""


OUTER_RUN = """
import sys
from pathlib import Path

import specflow
from specflow.decomposition import SerialDecomposition
from specflow.equation import Equation
from specflow.integrators import IFRK4, FixedTimeStep
from specflow.mesh import Mesh
from specflow.outputs import Outputs
from specflow.simulation import Simulation
from specflow.processing.spectra import Shells
from specflow.terms import Diffusion

assert Path(specflow.__file__).is_relative_to(sys.argv[2])
mesh = Mesh(8, 1.0, 1, SerialDecomposition(8, 1))
equation = Equation("transport", "scalar", [Diffusion(mesh, "scalar", 0.1)])
simulation = Simulation(
    mesh, [equation], IFRK4(FixedTimeStep(0.1)), Outputs(sys.argv[1], 1.0)
)
simulation.run({"scalar": mesh.decomposition.to_spectral(mesh.coordinates[0])}, 0)
"""


def test_the_code_commit_is_empty_inside_another_repository(tmp_path: Path) -> None:
    mesh = make_mesh()
    outer = tmp_path / "outer"
    packages = outer / "site-packages"
    shutil.copytree(Path(specflow.__file__).parent, packages / "specflow")
    git = ["git", "-c", "user.name=outer", "-c", "user.email=outer@example.com"]
    git += ["-c", "commit.gpgsign=false"]
    subprocess.run([*git, "init", "-q"], cwd=outer, check=True)
    subprocess.run(
        [*git, "commit", "-q", "--allow-empty", "-m", "outer"], cwd=outer, check=True
    )

    subprocess.run(
        [sys.executable, "-c", OUTER_RUN, tmp_path, packages],
        env={**os.environ, "PYTHONPATH": str(packages)},
        check=True,
    )

    assert commit_of(tmp_path / "snapshot_000000.h5", mesh) == ""


@dataclass(frozen=True)
class OtherRankDecomposition(SerialDecomposition):
    @property
    @override
    def rank(self) -> int:
        return 1


def test_only_rank_0_writes(tmp_path: Path) -> None:
    mesh = Mesh(POINTS, LENGTH, 1, OtherRankDecomposition(POINTS, 1))

    make_simulation(mesh, Outputs(tmp_path / "outputs", INTERVAL)).run(
        {"velocity": exact_spectral(mesh, 0)}, 1
    )

    assert not (tmp_path / "outputs").exists()


@pytest.mark.parametrize(
    ("interval", "diagnostics_interval", "name", "match"),
    [
        (0.0, 1, "energy", "snapshot interval"),
        (math.inf, 1, "energy", "snapshot interval"),
        (math.nan, 1, "energy", "snapshot interval"),
        (INTERVAL, 0, "energy", "diagnostics interval"),
        (INTERVAL, 1, "time", "reserved"),
        (INTERVAL, 1, "step", "reserved"),
        (INTERVAL, 1, "energy/total", "'/'"),
    ],
)
def test_invalid_outputs_raise(
    tmp_path: Path, interval: float, diagnostics_interval: int, name: str, match: str
) -> None:
    def zero(state: State, time: float) -> torch.Tensor:
        return torch.zeros(())

    with pytest.raises(ValueError, match=match):
        Outputs(tmp_path, interval, {name: zero}, diagnostics_interval)


@pytest.mark.parametrize(
    ("name", "match"),
    [
        ("energy", "time series"),
        ("time", "reserved"),
        ("step", "reserved"),
        ("energy/spectrum", "'/'"),
    ],
)
def test_invalid_sampled_names_raise(tmp_path: Path, name: str, match: str) -> None:
    def zero(state: State, time: float) -> torch.Tensor:
        return torch.zeros(())

    with pytest.raises(ValueError, match=match):
        Outputs(tmp_path, INTERVAL, {"energy": zero}, sampled={name: zero})


@dataclass(frozen=True)
class FailingAfter(Scalar):
    failure: float
    time: Time = Time()

    @property
    @override
    def inputs(self) -> tuple[Diagnostic, ...]:
        return (self.time,)

    @override
    def compute(self, inputs: Sequence[torch.Tensor], context: Context) -> torch.Tensor:
        return torch.where(inputs[0] > self.failure, math.nan, 0.0)


def placed_outputs(
    path: Path, failure: float = math.inf, state_in_every_snapshot: bool = False
) -> Outputs:
    expressions = {
        "energy": Average(KineticEnergyPhysical(Variable("velocity"))),
        "failing": FailingAfter(failure),
    }
    return Outputs(
        path,
        INTERVAL,
        expressions=[expressions],
        state_in_every_snapshot=state_in_every_snapshot,
    )


def stored_groups(directory: Path) -> list[set[str]]:
    groups: list[set[str]] = []
    for path in snapshot_paths(directory):
        with h5py.File(path, "r") as snapshot:
            groups.append({str(name) for name in snapshot})
    return groups


def stored_time(path: Path) -> float:
    with h5py.File(path, "r") as snapshot:
        return float(torch.as_tensor(snapshot.attrs["time"]).item())


def test_by_default_only_the_final_snapshot_holds_the_state(tmp_path: Path) -> None:
    mesh = make_mesh()

    make_simulation(mesh, placed_outputs(tmp_path)).run(
        {"velocity": exact_spectral(mesh, 0)}, 1
    )

    assert stored_groups(tmp_path) == [{"diagnostics"}] * 4 + [{"diagnostics", "state"}]


def test_the_state_can_be_in_every_snapshot(tmp_path: Path) -> None:
    mesh = make_mesh()
    outputs = placed_outputs(tmp_path, state_in_every_snapshot=True)

    make_simulation(mesh, outputs).run({"velocity": exact_spectral(mesh, 0)}, 1)

    assert stored_groups(tmp_path) == [{"diagnostics", "state"}] * 5


def test_resume_starts_from_the_latest_snapshot_holding_the_state(
    tmp_path: Path,
) -> None:
    mesh = make_mesh()
    initial = {"velocity": exact_spectral(mesh, 0)}
    make_simulation(mesh, placed_outputs(tmp_path / "whole")).run(initial, 1.5)
    make_simulation(mesh, placed_outputs(tmp_path / "split")).run(initial, 0.5)
    with pytest.raises(FloatingPointError):
        make_simulation(mesh, placed_outputs(tmp_path / "split", 0.9)).resume(1.5)
    killed = (tmp_path / "split" / "snapshot_000003.h5").read_bytes()

    final = make_simulation(mesh, placed_outputs(tmp_path / "split")).resume(1.5)

    assert (tmp_path / "split" / "snapshot_000003.h5").read_bytes() == killed
    paths = snapshot_paths(tmp_path / "split")
    assert [stored_time(path) for path in paths] == [
        0.0,
        0.25,
        0.5,
        0.75,
        0.75,
        1.0,
        1.25,
        1.5,
    ]
    assert paths[-1].name == "snapshot_000007.h5"
    whole = load_snapshot(snapshot_paths(tmp_path / "whole")[-1], mesh)
    assert torch.equal(final["velocity"], whole.state["velocity"])
    steps = read_time_series(tmp_path / "split")["step"]
    assert torch.equal(steps, read_time_series(tmp_path / "whole")["step"])


def test_resume_from_a_directory_without_a_snapshot_holding_the_state_raises(
    tmp_path: Path,
) -> None:
    mesh = make_mesh()
    with pytest.raises(FloatingPointError):
        make_simulation(mesh, placed_outputs(tmp_path, 0.6)).run(
            {"velocity": exact_spectral(mesh, 0)}, 1
        )
    before = {path.name: path.read_bytes() for path in tmp_path.iterdir()}

    with pytest.raises(FileNotFoundError, match="no snapshot holding the state"):
        make_simulation(mesh, placed_outputs(tmp_path)).resume(1)

    assert {path.name: path.read_bytes() for path in tmp_path.iterdir()} == before
