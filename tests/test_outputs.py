import logging
import math
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import override

import h5py
import pytest
import torch
from conftest import AddFunction

import specflow
from specflow import flows
from specflow.decomposition import SerialDecomposition
from specflow.equation import Equation
from specflow.integrators import IFRK4, FixedTimeStep
from specflow.mesh import Mesh
from specflow.outputs import Outputs, load_snapshot, snapshots
from specflow.processing import diagnostics
from specflow.processing.diagnostics import (
    contribution_spectral,
    dissipation_rate,
    fluctuation_kinetic_energy,
    kinetic_energy,
)
from specflow.processing.distributions import histogram, raw_moments
from specflow.processing.evaluation import Request, apply, variable
from specflow.processing.operators import to_physical, z_slice
from specflow.processing.spectra import Shells, budget_spectrum, energy_spectrum
from specflow.processing.statistics import TIME_STATISTICS_NAME
from specflow.simulation import Simulation
from specflow.terms import Diffusion

POINTS = 16
LENGTH = 2 * math.pi
VISCOSITY = 0.5
AMPLITUDES = {1: 1.0, 2: -0.5, 3: 0.25}
TIME_STEP = 0.1
INTERVAL = 0.25
ENERGY_REQUESTS: dict[str, Request] = {
    "kinetic_energy": kinetic_energy,
    "dissipation_rate": dissipation_rate,
}
VELOCITY_PHYSICAL = apply(to_physical, variable("velocity"))


def make_mesh() -> Mesh:
    return Mesh(POINTS, LENGTH, 1, SerialDecomposition(POINTS, 1))


def exact_spectral(mesh: Mesh, time: float) -> torch.Tensor:
    solution_physical = flows.diffusion_1d_physical(mesh, AMPLITUDES, VISCOSITY, time)
    return mesh.decomposition.to_spectral(solution_physical.unsqueeze(0))


def energy_outputs(
    mesh: Mesh,
    path: Path,
    requests: dict[str, Request] = ENERGY_REQUESTS,
    requests_interval: int = 1,
) -> Outputs:
    constants = {"mesh": mesh, "viscosity": VISCOSITY}
    return Outputs(path, INTERVAL, requests, requests_interval, constants)


def make_simulation(mesh: Mesh, outputs: Outputs) -> Simulation:
    equation = Equation(
        "momentum",
        "velocity",
        [Diffusion(mesh, "velocity", VISCOSITY, components=(1,))],
    )
    return Simulation(mesh, [equation], IFRK4(FixedTimeStep(TIME_STEP)), outputs)


def blowing_up(mesh: Mesh, time: float) -> torch.Tensor:
    return torch.tensor([1.0, math.nan if time > 0.3 else 1.0])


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
        return {
            name: read_dataset(series, name)
            for name in map(str, series)
            if name != "commit"
        }


def snapshot_paths(directory: Path) -> list[Path]:
    return sorted(directory.glob("snapshot_*.h5"))


def test_snapshots_sit_at_exact_output_times_with_their_metadata(
    tmp_path: Path,
) -> None:
    mesh = make_mesh()
    outputs = Outputs(tmp_path, INTERVAL)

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
    for key, tensor in final.items():
        assert torch.equal(loaded.state[key], tensor)


def test_a_run_ending_between_output_times_writes_a_snapshot_at_its_end(
    tmp_path: Path,
) -> None:
    mesh = make_mesh()
    outputs = Outputs(tmp_path, INTERVAL)

    make_simulation(mesh, outputs).run({"velocity": exact_spectral(mesh, 0)}, 0.6)

    times = [load_snapshot(path, mesh).time for path in snapshot_paths(tmp_path)]
    assert times == [0.0, 0.25, 0.5, 0.6]


def test_a_run_ending_within_the_landing_tolerance_writes_a_snapshot_at_time_0(
    tmp_path: Path,
) -> None:
    mesh = make_mesh()
    outputs = Outputs(tmp_path, INTERVAL)

    make_simulation(mesh, outputs).run({"velocity": exact_spectral(mesh, 0)}, 1e-12)

    times = [load_snapshot(path, mesh).time for path in snapshot_paths(tmp_path)]
    assert times == [0.0, 1e-12]


def test_the_time_series_holds_the_requests_every_n_steps(tmp_path: Path) -> None:
    mesh = make_mesh()
    outputs = energy_outputs(mesh, tmp_path, requests_interval=2)

    make_simulation(mesh, outputs).run({"velocity": exact_spectral(mesh, 0)}, 1)

    assert sorted(
        path.name for path in tmp_path.glob("*.h5") if "snapshot" not in path.name
    ) == ["time_series.h5"]
    series = read_time_series(tmp_path)
    assert sorted(series) == ["dissipation_rate", "kinetic_energy", "step", "time"]
    assert series["step"].tolist() == list(range(0, 13, 2))
    times = series["time"].tolist()
    assert times == pytest.approx([0, 0.2, 0.35, 0.5, 0.7, 0.85, 1.0], abs=1e-14)
    for row, time in enumerate(times):
        velocity_spectral = exact_spectral(mesh, time)
        energy = kinetic_energy(mesh, velocity_spectral)
        dissipation = dissipation_rate(mesh, velocity_spectral, VISCOSITY)
        torch.testing.assert_close(
            series["kinetic_energy"][row], energy, rtol=1e-12, atol=0
        )
        torch.testing.assert_close(
            series["dissipation_rate"][row], dissipation, rtol=1e-12, atol=0
        )


def test_results_of_every_shape_are_stacked_from_the_inputs_of_the_run(
    tmp_path: Path,
) -> None:
    mesh = make_mesh()
    shells = Shells(mesh)
    diffusion = apply(contribution_spectral, equation="momentum", term="diffusion")
    velocity_physical = apply(to_physical, variable("velocity"))
    requests: dict[str, Request] = {
        "energy_spectrum": energy_spectrum,
        "diffusion_budget_spectrum": apply(budget_spectrum, diffusion),
        "velocity_physical": velocity_physical,
        "velocity_slice": apply(z_slice, velocity_physical, index=3),
        "velocity": variable("velocity"),
    }
    outputs = Outputs(tmp_path, INTERVAL, requests, 1, {"mesh": mesh, "shells": shells})

    make_simulation(mesh, outputs).run({"velocity": exact_spectral(mesh, 0)}, 0.5)

    series = read_time_series(tmp_path)
    times = series["time"].tolist()
    assert series["step"].tolist() == list(range(7))
    states = [exact_spectral(mesh, time) for time in times]
    multiplier = -VISCOSITY * mesh.wavenumbers_squared
    expected = {
        "energy_spectrum": [energy_spectrum(shells, state) for state in states],
        "diffusion_budget_spectrum": [
            budget_spectrum(shells, state, multiplier * state) for state in states
        ],
        "velocity_physical": [mesh.decomposition.to_physical(s) for s in states],
        "velocity_slice": [mesh.decomposition.to_physical(s)[..., 3] for s in states],
        "velocity": states,
    }
    for name, rows in expected.items():
        assert series[name].shape == (len(times), *rows[0].shape)
        torch.testing.assert_close(series[name], torch.stack(rows), rtol=0, atol=1e-13)


def test_a_non_finite_result_raises_with_its_name_step_and_time(
    tmp_path: Path, add_function: AddFunction
) -> None:
    mesh = make_mesh()
    add_function(blowing_up)
    outputs = energy_outputs(mesh, tmp_path, {"blown": blowing_up})

    with pytest.raises(FloatingPointError, match="'blown'.*step 4, time 0.35"):
        make_simulation(mesh, outputs).run({"velocity": exact_spectral(mesh, 0)}, 1)

    assert [path.name for path in snapshot_paths(tmp_path)] == [
        "snapshot_000000.h5",
        "snapshot_000001.h5",
    ]
    assert read_time_series(tmp_path)["step"].tolist() == [0, 1, 2, 3]


def test_a_bad_request_is_refused_before_the_first_step(tmp_path: Path) -> None:
    mesh = make_mesh()
    outputs = Outputs(tmp_path, INTERVAL, ENERGY_REQUESTS, 1, {"mesh": mesh})

    with pytest.raises(ValueError, match="nothing named 'viscosity'"):
        make_simulation(mesh, outputs).run({"velocity": exact_spectral(mesh, 0)}, 1)

    assert list(tmp_path.iterdir()) == []


def test_a_bad_request_on_resume_leaves_the_directory_untouched(
    tmp_path: Path,
) -> None:
    mesh = make_mesh()
    initial = {"velocity": exact_spectral(mesh, 0)}
    make_simulation(mesh, energy_outputs(mesh, tmp_path)).run(initial, 0.5)
    before = {path.name: path.read_bytes() for path in tmp_path.iterdir()}
    outputs = Outputs(tmp_path, INTERVAL, ENERGY_REQUESTS, 1, {"mesh": mesh})

    with pytest.raises(ValueError, match="nothing named 'viscosity'"):
        make_simulation(mesh, outputs).resume(1)

    assert {path.name: path.read_bytes() for path in tmp_path.iterdir()} == before


@pytest.mark.parametrize("name", ["state", "time", "equations", "velocity_spectral"])
def test_a_constant_named_like_an_input_of_the_run_raises(
    tmp_path: Path, name: str
) -> None:
    mesh = make_mesh()
    constants = {"mesh": mesh, "viscosity": VISCOSITY, name: 0.0}
    outputs = Outputs(tmp_path, INTERVAL, ENERGY_REQUESTS, 1, constants)

    with pytest.raises(ValueError, match=f"constants named like inputs.*: {name}$"):
        make_simulation(mesh, outputs).run({"velocity": exact_spectral(mesh, 0)}, 1)

    assert list(tmp_path.iterdir()) == []


def test_a_run_failing_before_its_first_snapshot_leaves_the_directory_fresh(
    tmp_path: Path, add_function: AddFunction
) -> None:
    mesh = make_mesh()
    initial = {"velocity": exact_spectral(mesh, 0)}

    def not_a_number(mesh: Mesh) -> torch.Tensor:
        return torch.tensor(math.nan)

    add_function(not_a_number)
    with pytest.raises(FloatingPointError, match="'nan'.*step 0, time 0"):
        make_simulation(
            mesh, energy_outputs(mesh, tmp_path, {"nan": not_a_number})
        ).run(initial, 1)
    assert list(tmp_path.iterdir()) == []

    make_simulation(mesh, energy_outputs(mesh, tmp_path)).run(initial, 1)

    assert len(snapshot_paths(tmp_path)) == 5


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


def test_a_run_writes_and_resumes_from_snapshots_only(tmp_path: Path) -> None:
    mesh = make_mesh()
    initial = {"velocity": exact_spectral(mesh, 0)}
    make_simulation(mesh, Outputs(tmp_path, INTERVAL)).run(initial, 0.5)

    make_simulation(mesh, Outputs(tmp_path, INTERVAL)).resume(1)

    assert not (tmp_path / "time_series.h5").exists()
    times = [load_snapshot(path, mesh).time for path in snapshot_paths(tmp_path)]
    assert times == pytest.approx([0, 0.25, 0.5, 0.75, 1.0], abs=1e-14)


def test_resume_depends_only_on_the_state_in_the_snapshots(tmp_path: Path) -> None:
    mesh = make_mesh()
    initial = {"velocity": exact_spectral(mesh, 0)}
    make_simulation(mesh, Outputs(tmp_path / "whole", INTERVAL)).run(initial, 1)
    split = tmp_path / "split"
    make_simulation(mesh, Outputs(split, INTERVAL)).run(initial, 0.5)
    for snapshot in snapshots(split, mesh):
        snapshot.write(
            "energy", diagnostics.kinetic_energy(mesh, snapshot.state["velocity"])
        )
    (split / TIME_STATISTICS_NAME).write_bytes(b"earlier statistic")

    final = make_simulation(mesh, Outputs(split, INTERVAL)).resume(1)

    whole = [load_snapshot(p, mesh) for p in snapshot_paths(tmp_path / "whole")]
    resumed = [load_snapshot(p, mesh) for p in snapshot_paths(split)]
    assert [(s.time, s.step) for s in resumed] == [(s.time, s.step) for s in whole]
    assert torch.equal(final["velocity"], whole[-1].state["velocity"])
    for path in snapshot_paths(split)[3:]:
        with h5py.File(path, "r") as snapshot:
            assert sorted(snapshot) == ["state"]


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


def test_resume_cuts_the_time_series_back_to_the_latest_snapshot(
    tmp_path: Path, add_function: AddFunction
) -> None:
    mesh = make_mesh()
    initial = {"velocity": exact_spectral(mesh, 0)}
    blocking = tmp_path / "split" / "snapshot_000002.h5"

    def block_the_third_snapshot(mesh: Mesh, time: float) -> torch.Tensor:
        if time > INTERVAL:
            blocking.touch()
        return torch.zeros(())

    def zero(mesh: Mesh, time: float) -> torch.Tensor:
        return torch.zeros(())

    add_function(block_the_third_snapshot)
    add_function(zero)
    blocked: dict[str, Request] = {**ENERGY_REQUESTS, "block": block_the_third_snapshot}
    unblocked: dict[str, Request] = {**ENERGY_REQUESTS, "block": zero}
    whole = energy_outputs(mesh, tmp_path / "whole", unblocked)
    make_simulation(mesh, whole).run(initial, 1)
    split = energy_outputs(mesh, tmp_path / "split", blocked)
    with pytest.raises(FileExistsError):
        make_simulation(mesh, split).run(initial, 1)
    blocking.unlink()
    assert read_time_series(tmp_path / "split")["step"].tolist() == list(range(7))

    resumed = energy_outputs(mesh, tmp_path / "split", unblocked)
    make_simulation(mesh, resumed).resume(1)

    whole_series = read_time_series(tmp_path / "whole")
    split_series = read_time_series(tmp_path / "split")
    assert whole_series.keys() == split_series.keys()
    for name, column in whole_series.items():
        assert torch.equal(split_series[name], column)


@pytest.mark.parametrize(
    "requests",
    [
        {"kinetic_energy": kinetic_energy},
        {**ENERGY_REQUESTS, "fluctuation_kinetic_energy": fluctuation_kinetic_energy},
    ],
)
def test_resume_with_other_request_names_raises(
    tmp_path: Path, requests: dict[str, Request]
) -> None:
    mesh = make_mesh()
    initial = {"velocity": exact_spectral(mesh, 0)}
    make_simulation(mesh, energy_outputs(mesh, tmp_path)).run(initial, 0.5)
    before = {path.name: path.read_bytes() for path in tmp_path.iterdir()}

    with pytest.raises(ValueError, match="time series holds the requests"):
        make_simulation(mesh, energy_outputs(mesh, tmp_path, requests)).resume(1)

    assert {path.name: path.read_bytes() for path in tmp_path.iterdir()} == before


@pytest.mark.parametrize(
    ("stored", "resumed", "match"),
    [
        (
            apply(histogram, VELOCITY_PHYSICAL, bound=2.0, bins=4),
            apply(histogram, VELOCITY_PHYSICAL, bound=2.0, bins=8),
            r"'distribution' in rows of shape \(1, 6\), expected \(1, 10\)",
        ),
        (
            apply(raw_moments, VELOCITY_PHYSICAL),
            apply(raw_moments, VELOCITY_PHYSICAL, order=2),
            r"'distribution' in rows of shape \(4, 1\), expected \(2, 1\)",
        ),
    ],
)
def test_resume_with_other_result_shapes_raises_before_the_first_step(
    tmp_path: Path, stored: Request, resumed: Request, match: str
) -> None:
    mesh = make_mesh()
    initial = {"velocity": exact_spectral(mesh, 0)}
    requests: dict[str, Request] = {**ENERGY_REQUESTS, "distribution": stored}
    make_simulation(mesh, energy_outputs(mesh, tmp_path, requests)).run(initial, 0.5)
    before = {path.name: path.read_bytes() for path in tmp_path.iterdir()}
    requests["distribution"] = resumed

    with pytest.raises(ValueError, match=match):
        make_simulation(mesh, energy_outputs(mesh, tmp_path, requests)).resume(1)

    assert {path.name: path.read_bytes() for path in tmp_path.iterdir()} == before


def test_resume_with_requests_after_a_run_without_raises(tmp_path: Path) -> None:
    mesh = make_mesh()
    initial = {"velocity": exact_spectral(mesh, 0)}
    make_simulation(mesh, Outputs(tmp_path, INTERVAL)).run(initial, 0.5)
    before = {path.name: path.read_bytes() for path in tmp_path.iterdir()}

    with pytest.raises(ValueError, match=r"holds the requests \[\], expected"):
        make_simulation(mesh, energy_outputs(mesh, tmp_path)).resume(1)

    assert {path.name: path.read_bytes() for path in tmp_path.iterdir()} == before


def test_resume_lands_on_the_uninterrupted_output_times_of_an_inexact_interval(
    tmp_path: Path,
) -> None:
    mesh = make_mesh()
    interval = 1.3
    initial = {"velocity": exact_spectral(mesh, 0)}
    make_simulation(mesh, Outputs(tmp_path / "whole", interval)).run(initial, 8)
    make_simulation(mesh, Outputs(tmp_path / "split", interval)).run(initial, interval)

    final = make_simulation(mesh, Outputs(tmp_path / "split", interval)).resume(8)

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
    make_simulation(mesh, Outputs(tmp_path, INTERVAL)).run(initial, 0.6)

    make_simulation(mesh, Outputs(tmp_path, INTERVAL)).resume(1)

    times = [load_snapshot(path, mesh).time for path in snapshot_paths(tmp_path)]
    assert times == [0.0, 0.25, 0.5, 0.6, 0.75, 1.0]


def test_a_snapshot_holds_the_state_alone_until_processed(tmp_path: Path) -> None:
    mesh = make_mesh()

    make_simulation(mesh, energy_outputs(mesh, tmp_path)).run(
        {"velocity": exact_spectral(mesh, 0)}, 0
    )

    with h5py.File(tmp_path / "snapshot_000000.h5", "r") as snapshot:
        assert list(snapshot) == ["state"]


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


def test_resume_after_a_failed_output_time_reproduces_the_uninterrupted_run(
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

    whole = [load_snapshot(p, mesh) for p in snapshot_paths(tmp_path / "whole")]
    split = [load_snapshot(p, mesh) for p in snapshot_paths(tmp_path / "split")]
    assert [(s.time, s.step) for s in split] == [(s.time, s.step) for s in whole]
    for one, other in zip(split, whole, strict=True):
        assert torch.equal(one.state["velocity"], other.state["velocity"])
    whole_series = read_time_series(tmp_path / "whole")
    split_series = read_time_series(tmp_path / "split")
    for name, column in whole_series.items():
        assert torch.equal(split_series[name], column)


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


def test_the_plan_is_logged_once_per_run(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    mesh = make_mesh()
    simulation = make_simulation(mesh, energy_outputs(mesh, tmp_path))

    with caplog.at_level(logging.INFO, logger="specflow"):
        simulation.run({"velocity": exact_spectral(mesh, 0)}, 1)

    plans = [r for r in caplog.records if r.name == "specflow.processing.evaluation"]
    assert [r.levelno for r in plans] == [logging.INFO]
    lines = plans[0].getMessage().splitlines()
    assert lines[0] == "evaluation plan of 2 nodes:"
    assert [line.split()[1] for line in lines[1:]] == [
        "kinetic_energy",
        "dissipation_rate",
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


def head_commit() -> str:
    return subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=Path(__file__).parent,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()


def test_the_code_commit_is_stored_in_a_git_checkout(tmp_path: Path) -> None:
    mesh = make_mesh()
    head = head_commit()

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


def test_each_row_of_the_time_series_holds_the_commit_of_its_code(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mesh = make_mesh()
    initial = {"velocity": exact_spectral(mesh, 0)}
    with monkeypatch.context() as without_git:
        without_git.setenv("PATH", "")
        make_simulation(mesh, energy_outputs(mesh, tmp_path)).run(initial, 0.5)

    make_simulation(mesh, energy_outputs(mesh, tmp_path)).resume(1)

    with h5py.File(tmp_path / "time_series.h5", "r") as series:
        dataset = series["commit"]
        assert isinstance(dataset, h5py.Dataset)
        commits = list(map(str, dataset.asstr()[()]))
    assert read_time_series(tmp_path)["step"].tolist() == list(range(13))
    assert commits == 7 * [""] + 6 * [head_commit()]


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

    make_simulation(mesh, energy_outputs(mesh, tmp_path / "outputs")).run(
        {"velocity": exact_spectral(mesh, 0)}, 1
    )

    assert not (tmp_path / "outputs").exists()


@pytest.mark.parametrize("interval", [0.0, math.inf, math.nan])
def test_an_invalid_snapshot_interval_raises(tmp_path: Path, interval: float) -> None:
    with pytest.raises(ValueError, match="snapshot interval"):
        Outputs(tmp_path, interval)


@pytest.mark.parametrize(
    ("requests_interval", "name", "match"),
    [
        (0, "kinetic_energy", "requests interval"),
        (1, "time", "reserved"),
        (1, "step", "reserved"),
        (1, "commit", "reserved"),
        (1, "energy/total", "'/'"),
    ],
)
def test_invalid_requests_raise(
    tmp_path: Path, requests_interval: int, name: str, match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        Outputs(tmp_path, INTERVAL, {name: kinetic_energy}, requests_interval)
