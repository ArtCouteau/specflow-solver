import math
import subprocess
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
from specflow.outputs import (
    Outputs,
    Snapshot,
    SnapshotDiagnostics,
    load_snapshot,
    process_snapshots,
)
from specflow.processing import diagnostics, spectra
from specflow.processing.spectra import Shells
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


def energies(mesh: Mesh) -> SnapshotDiagnostics:
    shells = Shells(mesh)

    def compute(snapshot: Snapshot) -> dict[str, torch.Tensor]:
        velocity_spectral = snapshot.state["velocity"]
        return {
            "kinetic_energy": diagnostics.kinetic_energy(mesh, velocity_spectral),
            "energy_spectrum": spectra.energy_spectrum(shells, velocity_spectral),
            "sample_time": torch.tensor(snapshot.time),
            "sample_step": torch.tensor(snapshot.step),
        }

    return compute


def dissipation(mesh: Mesh) -> SnapshotDiagnostics:
    def compute(snapshot: Snapshot) -> dict[str, torch.Tensor]:
        velocity_spectral = snapshot.state["velocity"]
        return {
            "dissipation": diagnostics.dissipation(mesh, velocity_spectral, VISCOSITY)
        }

    return compute


def returning(name: str) -> SnapshotDiagnostics:
    def compute(snapshot: Snapshot) -> dict[str, torch.Tensor]:
        return {name: torch.zeros(())}

    return compute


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

    process_snapshots(tmp_path, mesh, energies(mesh))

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

    process_snapshots(tmp_path, mesh, dissipation(mesh))

    for path in paths:
        assert read_commits(path) == {"dissipation": head_commit()}


def make_forcing(mesh: Mesh) -> OrnsteinUhlenbeckForcing:
    return OrnsteinUhlenbeckForcing(mesh, 0.5, 0.7, 2.0, 3)


def forced_run(
    mesh: Mesh, forcing: OrnsteinUhlenbeckForcing, outputs: Outputs
) -> list[Path]:
    terms = [
        Diffusion(mesh, "velocity", 0.05, components=(mesh.dimension,)),
        DivergenceAdvection(mesh, TwoThirdsDealiasing(mesh), "velocity"),
        forcing,
    ]
    equation = Equation("momentum", "velocity", terms, projection=mesh.project)
    simulation = Simulation(mesh, [equation], IFRK4(FixedTimeStep(0.05)), outputs)
    velocity_physical = flows.taylor_green_2d_physical(mesh, 0.05, 0)
    simulation.run({"velocity": mesh.decomposition.to_spectral(velocity_physical)}, 0.3)
    return snapshot_paths(outputs.path)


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
    in_run_forcing = make_forcing(mesh)

    def in_run(state: State, time: float) -> torch.Tensor:
        return forcing_budget_spectrum(shells, in_run_forcing, state, time)

    sampled = {"forcing_budget_spectrum": in_run}
    references = forced_run(
        mesh, in_run_forcing, Outputs(tmp_path / "in_run", 0.1, sampled=sampled)
    )
    paths = forced_run(mesh, make_forcing(mesh), Outputs(tmp_path / "offline", 0.1))
    before = [contents(path) for path in paths]
    offline_forcing = make_forcing(mesh)

    def offline(snapshot: Snapshot) -> dict[str, torch.Tensor]:
        saved = snapshot.stochastic_processes["forcing"]
        offline_forcing.stochastic_processes[0].resume(saved)
        spectrum = forcing_budget_spectrum(
            shells, offline_forcing, snapshot.state, snapshot.time
        )
        return {"forcing_budget_spectrum": spectrum}

    process_snapshots(tmp_path / "offline", mesh, offline)

    assert len(paths) == len(references) == 4
    for path, reference, held in zip(paths, references, before, strict=True):
        spectrum = read_diagnostics(path)["forcing_budget_spectrum"]
        assert spectrum.abs().max().item() > 0
        expected = read_diagnostics(reference)["forcing_budget_spectrum"]
        assert torch.equal(spectrum, expected)
        assert contents(path) == held


def test_a_second_pass_adds_new_names(tmp_path: Path) -> None:
    mesh = make_mesh()
    paths = run(mesh, tmp_path)
    process_snapshots(tmp_path, mesh, energies(mesh))
    first = [read_diagnostics(path) for path in paths]

    process_snapshots(tmp_path, mesh, dissipation(mesh))

    for path, held in zip(paths, first, strict=True):
        stored = read_diagnostics(path)
        assert stored.keys() == held.keys() | {"dissipation"}
        for name, values in held.items():
            assert torch.equal(stored[name], values)


@pytest.mark.parametrize(
    ("name", "match"),
    [
        ("held", "already holds"),
        ("time", "reserved"),
        ("step", "reserved"),
        ("energy/total", "'/'"),
    ],
)
def test_a_refused_name_writes_nothing(tmp_path: Path, name: str, match: str) -> None:
    mesh = make_mesh()
    paths = run(mesh, tmp_path)
    process_snapshots(tmp_path, mesh, returning("held"), indices=[len(paths) - 1])

    def with_name(snapshot: Snapshot) -> dict[str, torch.Tensor]:
        return {"dissipation": torch.zeros(()), name: torch.zeros(())}

    with pytest.raises(ValueError, match=match):
        process_snapshots(tmp_path, mesh, with_name)

    assert [read_diagnostics(path).keys() for path in paths] == 4 * [set()] + [{"held"}]


def test_a_snapshot_returning_other_names_than_the_first_raises(
    tmp_path: Path,
) -> None:
    mesh = make_mesh()
    paths = run(mesh, tmp_path)

    def changing(snapshot: Snapshot) -> dict[str, torch.Tensor]:
        name = "early" if snapshot.time < 0.6 else "late"
        return {name: torch.zeros(())}

    with pytest.raises(ValueError, match="snapshot_000003.*'late'.*'early'"):
        process_snapshots(tmp_path, mesh, changing)

    assert [read_diagnostics(path).keys() for path in paths] == 3 * [{"early"}] + 2 * [
        set()
    ]


def test_a_chosen_subset_of_snapshots_leaves_the_others_untouched(
    tmp_path: Path,
) -> None:
    mesh = make_mesh()
    run(mesh, tmp_path, 0.5)
    added = make_simulation(mesh, tmp_path)
    added.resume(1.0)
    paths = snapshot_paths(tmp_path)
    before = [path.read_bytes() for path in paths]

    process_snapshots(tmp_path, mesh, energies(mesh), indices=range(3, 5))

    assert [path.read_bytes() for path in paths[:3]] == before[:3]
    for index in (3, 4):
        stored = read_diagnostics(paths[index])
        assert stored["sample_time"].item() == index * INTERVAL


def test_a_missing_snapshot_raises(tmp_path: Path) -> None:
    mesh = make_mesh()
    run(mesh, tmp_path)

    with pytest.raises(FileNotFoundError, match="snapshot_000007"):
        process_snapshots(tmp_path, mesh, energies(mesh), indices=[2, 7])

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

    def recording(snapshot: Snapshot) -> dict[str, torch.Tensor]:
        times.append(snapshot.time)
        return {
            "kinetic_energy": diagnostics.kinetic_energy(
                mesh, snapshot.state["velocity"]
            )
        }

    process_snapshots(tmp_path, mesh, recording)

    assert times == [index * INTERVAL for index in range(5)]
    assert [path.read_bytes() for path in paths] == before
