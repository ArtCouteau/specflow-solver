import math
import subprocess
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import override

import h5py
import pytest
import torch

from specflow import flows
from specflow.dealiasing import TwoThirdsDealiasing
from specflow.decomposition import SerialDecomposition
from specflow.equation import Equation
from specflow.integrators import IFRK4, FixedTimeStep
from specflow.mesh import Mesh
from specflow.outputs import Outputs, load_snapshot, snapshots
from specflow.processing import diagnostics, spectra
from specflow.processing.diagnostics import contribution_spectral, kinetic_energy
from specflow.processing.evaluation import Request, apply, evaluate
from specflow.processing.spectra import Shells, budget_spectrum
from specflow.simulation import Simulation
from specflow.terms import (
    Diffusion,
    DivergenceAdvection,
    OrnsteinUhlenbeckForcing,
    State,
)

POINTS = 16
LENGTH = 2 * math.pi
VISCOSITY = 0.5
AMPLITUDES = {1: 1.0, 2: -0.5, 3: 0.25}
TIME_STEP = 0.1
INTERVAL = 0.25


def make_mesh() -> Mesh:
    return Mesh(POINTS, LENGTH, 1, SerialDecomposition(POINTS, 1))


def initial_state(mesh: Mesh) -> dict[str, torch.Tensor]:
    velocity_physical = flows.diffusion_1d_physical(mesh, AMPLITUDES, VISCOSITY, 0)
    return {"velocity": mesh.decomposition.to_spectral(velocity_physical.unsqueeze(0))}


def exact_energy(time: float) -> float:
    return sum(
        0.25 * amplitude**2 * math.exp(-2 * VISCOSITY * integer**2 * time)
        for integer, amplitude in AMPLITUDES.items()
    )


def make_simulation(mesh: Mesh, path: Path) -> Simulation:
    equation = Equation(
        "momentum",
        "velocity",
        [Diffusion(mesh, "velocity", VISCOSITY, components=(1,))],
    )
    return Simulation(
        mesh, [equation], IFRK4(FixedTimeStep(TIME_STEP)), Outputs(path, INTERVAL)
    )


def run(mesh: Mesh, path: Path, end: float = 1.0) -> list[Path]:
    make_simulation(mesh, path).run(initial_state(mesh), end)
    return snapshot_paths(path)


def snapshot_paths(directory: Path) -> list[Path]:
    return sorted(directory.glob("snapshot_*.h5"))


def write_energies(
    directory: Path, mesh: Mesh, indices: Iterable[int] | None = None
) -> None:
    shells = Shells(mesh)
    for snapshot in snapshots(directory, mesh, indices):
        velocity_spectral = snapshot.state["velocity"]
        snapshot.write(
            "kinetic_energy", diagnostics.kinetic_energy(mesh, velocity_spectral)
        )
        snapshot.write(
            "energy_spectrum", spectra.energy_spectrum(shells, velocity_spectral)
        )
        snapshot.write("sample_time", torch.tensor(snapshot.time))
        snapshot.write("sample_step", torch.tensor(snapshot.step))


def write_dissipation(directory: Path, mesh: Mesh) -> None:
    for snapshot in snapshots(directory, mesh):
        velocity_spectral = snapshot.state["velocity"]
        snapshot.write(
            "dissipation",
            diagnostics.dissipation_rate(mesh, velocity_spectral, VISCOSITY),
        )


def read_diagnostics(path: Path) -> dict[str, torch.Tensor]:
    with h5py.File(path, "r") as snapshot:
        group = snapshot.get("diagnostics")
        if group is None:
            return {}
        assert isinstance(group, h5py.Group)
        values: dict[str, torch.Tensor] = {}
        for name in group:
            dataset = group[name]
            assert isinstance(dataset, h5py.Dataset)
            values[str(name)] = torch.as_tensor(dataset[()])
        return values


def read_time_series(directory: Path) -> dict[str, torch.Tensor]:
    with h5py.File(directory / "time_series.h5", "r") as series:
        values: dict[str, torch.Tensor] = {}
        for name in map(str, series):
            dataset = series[name]
            assert isinstance(dataset, h5py.Dataset)
            if name != "commit":
                values[name] = torch.as_tensor(dataset[()])
        return values


def read_commits(path: Path) -> dict[str, str]:
    with h5py.File(path, "r") as snapshot:
        group = snapshot["diagnostics"]
        assert isinstance(group, h5py.Group)
        commits: dict[str, str] = {}
        for name in group:
            commit = group[name].attrs["commit"]
            assert isinstance(commit, str)
            commits[str(name)] = commit
        return commits


def contents(path: Path) -> dict[str, object]:
    found: dict[str, object] = {}
    with h5py.File(path, "r") as snapshot:
        found["attrs"] = {str(k): str(v) for k, v in snapshot.attrs.items()}

        def visit(name: str, entry: object) -> None:
            if isinstance(entry, h5py.Dataset) and not name.startswith("diagnostics"):
                found[name] = torch.as_tensor(entry[()]).numpy().tobytes()

        snapshot.visititems(visit)
    return found


def head_commit() -> str:
    return subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=Path(__file__).parent,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()


def test_each_snapshot_gains_the_diagnostics_of_its_state(tmp_path: Path) -> None:
    mesh = make_mesh()
    paths = run(mesh, tmp_path)

    write_energies(tmp_path, mesh)

    assert len(paths) == 5
    shells = Shells(mesh)
    for index, path in enumerate(paths):
        stored = read_diagnostics(path)
        assert stored.keys() == {
            "kinetic_energy",
            "energy_spectrum",
            "sample_time",
            "sample_step",
        }
        state = load_snapshot(path, mesh).state
        assert stored["sample_time"].item() == index * INTERVAL
        assert stored["sample_step"].item() == 3 * index
        assert stored["kinetic_energy"].item() == pytest.approx(
            exact_energy(index * INTERVAL), rel=1e-10
        )
        assert torch.equal(
            stored["energy_spectrum"],
            spectra.energy_spectrum(shells, state["velocity"]),
        )


def test_each_diagnostic_carries_the_commit_of_the_code(tmp_path: Path) -> None:
    mesh = make_mesh()
    paths = run(mesh, tmp_path, 0.5)

    write_dissipation(tmp_path, mesh)

    for path in paths:
        assert read_commits(path) == {"dissipation": head_commit()}


def make_forcing(mesh: Mesh) -> OrnsteinUhlenbeckForcing:
    return OrnsteinUhlenbeckForcing(mesh, 0.5, 0.7, 2.0, 3)


def forced_equation(mesh: Mesh, forcing: OrnsteinUhlenbeckForcing) -> Equation:
    terms = [
        Diffusion(mesh, "velocity", 0.05, components=(mesh.dimension,)),
        DivergenceAdvection(mesh, TwoThirdsDealiasing(mesh), "velocity"),
        forcing,
    ]
    return Equation("momentum", "velocity", terms, projection=mesh.project)


def forced_run(
    mesh: Mesh,
    forcing: OrnsteinUhlenbeckForcing,
    outputs: Outputs | None,
    end: float = 0.3,
) -> dict[str, torch.Tensor]:
    equation = forced_equation(mesh, forcing)
    simulation = Simulation(mesh, [equation], IFRK4(FixedTimeStep(0.05)), outputs)
    velocity_physical = flows.taylor_green_2d_physical(mesh, 0.05, 0)
    initial = {"velocity": mesh.decomposition.to_spectral(velocity_physical)}
    return simulation.run(initial, end)


def forcing_budget_spectrum(
    shells: Shells, forcing: OrnsteinUhlenbeckForcing, state: State, time: float
) -> torch.Tensor:
    contribution_spectral = shells.mesh.project(forcing.contribution(state, time))
    return spectra.budget_spectrum(shells, state["velocity"], contribution_spectral)


def test_a_forcing_budget_spectrum_comes_from_the_stochastic_processes(
    tmp_path: Path,
) -> None:
    mesh = Mesh(8, LENGTH, 2, SerialDecomposition(8, 2))
    shells = Shells(mesh)
    times = [0.0, 0.1, 0.2, 0.3]
    references: list[torch.Tensor] = []
    for time in times:
        live_forcing = make_forcing(mesh)
        state = forced_run(mesh, live_forcing, None, time)
        references.append(
            forcing_budget_spectrum(shells, live_forcing, state, time).cpu()
        )
    forced_run(mesh, make_forcing(mesh), Outputs(tmp_path / "offline", 0.1))
    paths = snapshot_paths(tmp_path / "offline")
    before = [contents(path) for path in paths]
    offline_forcing = make_forcing(mesh)

    for snapshot in snapshots(tmp_path / "offline", mesh):
        saved = snapshot.stochastic_processes["forcing"]
        offline_forcing.stochastic_processes[0].resume(saved)
        snapshot.write(
            "forcing_budget_spectrum",
            forcing_budget_spectrum(
                shells, offline_forcing, snapshot.state, snapshot.time
            ),
        )

    assert len(paths) == len(references) == 4
    for path, reference, held in zip(paths, references, before, strict=True):
        spectrum = read_diagnostics(path)["forcing_budget_spectrum"]
        assert spectrum.abs().max().item() > 0
        torch.testing.assert_close(spectrum, reference, rtol=1e-12, atol=1e-15)
        assert contents(path) == held


def test_the_offline_pass_equals_the_online_pass_at_the_output_times(
    tmp_path: Path,
) -> None:
    mesh = Mesh(8, LENGTH, 2, SerialDecomposition(8, 2))
    constants = {"mesh": mesh, "shells": Shells(mesh)}
    forcing = apply(contribution_spectral, equation="momentum", term="forcing")
    requests: dict[str, Request] = {
        "kinetic_energy": kinetic_energy,
        "forcing_budget_spectrum": apply(budget_spectrum, forcing),
    }
    outputs = Outputs(tmp_path, 0.1, requests, 1, constants)
    forced_run(mesh, make_forcing(mesh), outputs)
    online = read_time_series(tmp_path)
    offline_forcing = make_forcing(mesh)
    equations = (forced_equation(mesh, offline_forcing),)

    steps: list[int] = []
    for snapshot in snapshots(tmp_path, mesh):
        saved = snapshot.stochastic_processes["forcing"]
        offline_forcing.stochastic_processes[0].resume(saved)
        inputs = {
            **constants,
            "state": snapshot.state,
            "time": snapshot.time,
            "equations": equations,
            "velocity_spectral": snapshot.state["velocity"],
        }
        offline = evaluate(requests, inputs)
        row = online["step"].tolist().index(snapshot.step)
        steps.append(snapshot.step)
        for name, value in offline.items():
            assert value.abs().max().item() > 0
            torch.testing.assert_close(value, online[name][row], rtol=1e-12, atol=1e-15)

    assert steps == [0, 2, 4, 6]


def test_a_second_pass_adds_new_names(tmp_path: Path) -> None:
    mesh = make_mesh()
    paths = run(mesh, tmp_path)
    write_energies(tmp_path, mesh)
    first = [read_diagnostics(path) for path in paths]

    write_dissipation(tmp_path, mesh)

    for path, held in zip(paths, first, strict=True):
        stored = read_diagnostics(path)
        assert stored.keys() == held.keys() | {"dissipation"}
        for name, values in held.items():
            assert torch.equal(stored[name], values)


@pytest.mark.parametrize(
    ("name", "match"),
    [("time", "reserved"), ("step", "reserved"), ("energy/total", "'/'")],
)
def test_a_refused_name_keeps_the_earlier_writes(
    tmp_path: Path, name: str, match: str
) -> None:
    mesh = make_mesh()
    paths = run(mesh, tmp_path)

    with pytest.raises(ValueError, match=match):
        for snapshot in snapshots(tmp_path, mesh):
            snapshot.write("dissipation", torch.zeros(()))
            snapshot.write(name, torch.zeros(()))

    stored = [read_diagnostics(path).keys() for path in paths]
    assert stored == [{"dissipation"}] + 4 * [set()]


def test_a_name_a_snapshot_holds_is_refused_at_that_snapshot(tmp_path: Path) -> None:
    mesh = make_mesh()
    paths = run(mesh, tmp_path)
    for snapshot in snapshots(tmp_path, mesh, [3]):
        snapshot.write("held", torch.ones(()))

    with pytest.raises(ValueError, match="snapshot_000003.*already holds.*'held'"):
        for snapshot in snapshots(tmp_path, mesh):
            snapshot.write("held", torch.zeros(()))

    stored = [read_diagnostics(path) for path in paths]
    assert [values.keys() for values in stored] == 4 * [{"held"}] + [set()]
    assert [values["held"].item() for values in stored[:4]] == [0, 0, 0, 1]


def test_a_name_written_twice_to_a_snapshot_is_refused(tmp_path: Path) -> None:
    mesh = make_mesh()
    paths = run(mesh, tmp_path, 0.5)

    with pytest.raises(ValueError, match="already holds"):
        for snapshot in snapshots(tmp_path, mesh):
            snapshot.write("dissipation", torch.ones(()))
            snapshot.write("dissipation", torch.zeros(()))

    assert read_diagnostics(paths[0]) == {"dissipation": torch.ones(())}


def test_a_chosen_subset_of_snapshots_leaves_the_others_untouched(
    tmp_path: Path,
) -> None:
    mesh = make_mesh()
    run(mesh, tmp_path, 0.5)
    added = make_simulation(mesh, tmp_path)
    added.resume(1.0)
    paths = snapshot_paths(tmp_path)
    before = [path.read_bytes() for path in paths]

    write_energies(tmp_path, mesh, range(3, 5))

    assert [path.read_bytes() for path in paths[:3]] == before[:3]
    for index in (3, 4):
        stored = read_diagnostics(paths[index])
        assert stored["sample_time"].item() == index * INTERVAL


def test_a_missing_snapshot_raises(tmp_path: Path) -> None:
    mesh = make_mesh()
    run(mesh, tmp_path)

    with pytest.raises(FileNotFoundError, match="snapshot_000007"):
        write_energies(tmp_path, mesh, [2, 7])

    assert read_diagnostics(tmp_path / "snapshot_000002.h5") == {}


@dataclass(frozen=True)
class OtherRankDecomposition(SerialDecomposition):
    @property
    @override
    def rank(self) -> int:
        return 1


def test_only_rank_0_writes_while_every_rank_computes(tmp_path: Path) -> None:
    paths = run(make_mesh(), tmp_path)
    before = [path.read_bytes() for path in paths]
    mesh = Mesh(POINTS, LENGTH, 1, OtherRankDecomposition(POINTS, 1))
    times: list[float] = []

    for snapshot in snapshots(tmp_path, mesh):
        times.append(snapshot.time)
        snapshot.write(
            "kinetic_energy",
            diagnostics.kinetic_energy(mesh, snapshot.state["velocity"]),
        )

    assert times == [index * INTERVAL for index in range(5)]
    assert [path.read_bytes() for path in paths] == before


def test_a_rank_other_than_0_refuses_as_rank_0_does(tmp_path: Path) -> None:
    run(make_mesh(), tmp_path, 0.5)
    mesh = Mesh(POINTS, LENGTH, 1, OtherRankDecomposition(POINTS, 1))

    with pytest.raises(ValueError, match="already holds"):
        for snapshot in snapshots(tmp_path, mesh):
            snapshot.write("dissipation", torch.zeros(()))
            snapshot.write("dissipation", torch.zeros(()))
