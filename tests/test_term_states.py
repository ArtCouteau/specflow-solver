import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import override

import h5py
import pytest
import torch

from specflow.decomposition import SerialDecomposition
from specflow.equation import Equation
from specflow.integrators import IFRK4, FixedTimeStep
from specflow.mesh import Mesh
from specflow.outputs import Outputs, Snapshot, load_snapshot
from specflow.simulation import Simulation
from specflow.terms import (
    Diffusion,
    LinearTerm,
    NonlinearTerm,
    State,
    StatefulTerm,
    Term,
)

POINTS = 8
TIME_STEP = 0.25
INTERVAL = 0.6


class Counter(StatefulTerm):
    """Adds the number of its advances to the mean of the scalar."""

    def __init__(self) -> None:
        self._count = torch.zeros((), dtype=torch.float64)
        self._elapsed = torch.zeros((), dtype=torch.float64)

    @property
    @override
    def name(self) -> str:
        return "counter"

    @property
    @override
    def reads(self) -> Mapping[str, tuple[int, ...]]:
        return {"scalar": ()}

    @property
    @override
    def term_state(self) -> Mapping[str, torch.Tensor]:
        return {"count": self._count, "elapsed": self._elapsed}

    @override
    def load(self, term_state: Mapping[str, torch.Tensor]) -> None:
        self._count = term_state["count"].clone()
        self._elapsed = term_state["elapsed"].clone()

    @override
    def reset(self) -> None:
        self._count = torch.zeros((), dtype=torch.float64)
        self._elapsed = torch.zeros((), dtype=torch.float64)

    @override
    def advance(self, time_step: float) -> None:
        self._count.add_(1)
        self._elapsed.add_(time_step)

    @override
    def contribution(self, state: State, time: float) -> torch.Tensor:
        contribution = torch.zeros_like(state["scalar"])
        contribution[..., 0] = self._count
        return contribution


def make_mesh() -> Mesh:
    return Mesh(POINTS, 2 * math.pi, 1, SerialDecomposition(POINTS, 1))


def make_simulation(
    mesh: Mesh, terms: Sequence[Term], outputs: Outputs | None = None
) -> Simulation:
    equation = Equation("transport", "scalar", terms)
    return Simulation(mesh, [equation], IFRK4(FixedTimeStep(TIME_STEP)), outputs)


def counter_outputs(path: Path, counter: Counter) -> Outputs:
    def count(state: State, time: float) -> torch.Tensor:
        return counter.term_state["count"].clone()

    def elapsed(state: State, time: float) -> torch.Tensor:
        return counter.term_state["elapsed"].clone()

    return Outputs(path, INTERVAL, {"count": count}, sampled={"elapsed": elapsed})


def initial_state(mesh: Mesh) -> dict[str, torch.Tensor]:
    return {"scalar": torch.zeros(mesh.spectral_shape, dtype=mesh.complex_dtype)}


def snapshots(directory: Path, mesh: Mesh) -> list[Snapshot]:
    paths = sorted(directory.glob("snapshot_*.h5"))
    return [load_snapshot(path, mesh) for path in paths]


def read_dataset(file: h5py.File, name: str) -> torch.Tensor:
    dataset = file[name]
    assert isinstance(dataset, h5py.Dataset)
    return torch.as_tensor(dataset[()])


def test_the_counter_is_a_nonlinear_term() -> None:
    assert isinstance(Counter(), NonlinearTerm)
    assert isinstance(Counter(), StatefulTerm)
    assert not isinstance(Diffusion(make_mesh(), "scalar", 0.1), StatefulTerm)


def test_the_term_state_is_frozen_over_a_step_and_advanced_once_after_it() -> None:
    mesh = make_mesh()
    counter = Counter()

    final = make_simulation(mesh, [counter]).run(initial_state(mesh), 1.0)

    assert math.isclose(final["scalar"][0].real.item(), TIME_STEP * 6, rel_tol=1e-15)
    assert counter.term_state["count"].item() == 4
    assert counter.term_state["elapsed"].item() == 1.0


def test_a_sampled_diagnostic_sees_the_term_state_of_its_own_time(
    tmp_path: Path,
) -> None:
    mesh = make_mesh()
    counter = Counter()
    outputs = counter_outputs(tmp_path, counter)

    make_simulation(mesh, [counter], outputs).run(initial_state(mesh), 1.5)

    paths = sorted(tmp_path.glob("snapshot_*.h5"))
    written = [load_snapshot(path, mesh) for path in paths]
    assert [s.time for s in written] == [0.0, 0.6, 1.2, 1.5]
    assert [s.step for s in written] == [0, 3, 6, 8]
    for path, snapshot in zip(paths, written, strict=True):
        with h5py.File(path) as file:
            elapsed = read_dataset(file, "diagnostics/elapsed").item()
        assert math.isclose(elapsed, snapshot.time, rel_tol=1e-14)
    with h5py.File(tmp_path / "time_series.h5") as series:
        count = read_dataset(series, "count")
        step = read_dataset(series, "step")
    assert torch.equal(count, step.to(count.dtype))


def test_run_resets_the_term_state_so_that_a_reused_term_restarts() -> None:
    mesh = make_mesh()
    counter = Counter()
    simulation = make_simulation(mesh, [counter])
    first = simulation.run(initial_state(mesh), 1.0)

    second = simulation.run(initial_state(mesh), 1.0)

    assert torch.equal(second["scalar"], first["scalar"])
    assert counter.term_state["count"].item() == 4


def test_one_stateful_term_in_two_equations_raises() -> None:
    mesh = make_mesh()
    counter = Counter()
    equations = [
        Equation("transport", "scalar", [counter]),
        Equation("tracer", "other", [counter]),
    ]

    with pytest.raises(ValueError, match="stateful term 'counter'.*more than once"):
        Simulation(mesh, equations, IFRK4(FixedTimeStep(TIME_STEP)))


def test_each_snapshot_holds_the_term_state_under_its_equation_and_term(
    tmp_path: Path,
) -> None:
    mesh = make_mesh()
    counter = Counter()
    outputs = counter_outputs(tmp_path, counter)

    make_simulation(mesh, [counter], outputs).run(initial_state(mesh), 1.5)

    for index, step in enumerate([0, 3, 6, 8]):
        path = tmp_path / f"snapshot_{index:06d}.h5"
        with h5py.File(path) as snapshot:
            stored = read_dataset(snapshot, "terms/transport/counter/count")
        loaded = load_snapshot(path, mesh).term_states
        assert stored.item() == step
        assert loaded.keys() == {"transport"}
        assert loaded["transport"].keys() == {"counter"}
        assert loaded["transport"]["counter"].keys() == {"count", "elapsed"}
        assert loaded["transport"]["counter"]["count"].item() == step


def test_a_snapshot_without_term_states_loads_none(tmp_path: Path) -> None:
    mesh = make_mesh()
    terms = [Diffusion(mesh, "scalar", 0.1)]

    make_simulation(mesh, terms, Outputs(tmp_path, INTERVAL)).run(
        initial_state(mesh), 0.0
    )

    with h5py.File(tmp_path / "snapshot_000000.h5") as snapshot:
        assert "terms" not in snapshot
    assert load_snapshot(tmp_path / "snapshot_000000.h5", mesh).term_states == {}


def test_a_resumed_run_reproduces_the_uninterrupted_one(tmp_path: Path) -> None:
    mesh = make_mesh()
    whole_counter = Counter()
    make_simulation(
        mesh, [whole_counter], counter_outputs(tmp_path / "whole", whole_counter)
    ).run(initial_state(mesh), 1.5)
    first = Counter()
    make_simulation(mesh, [first], counter_outputs(tmp_path / "split", first)).run(
        initial_state(mesh), 0.6
    )

    resumed = Counter()
    final = make_simulation(
        mesh, [resumed], counter_outputs(tmp_path / "split", resumed)
    ).resume(1.5)

    whole = snapshots(tmp_path / "whole", mesh)
    split = snapshots(tmp_path / "split", mesh)
    assert [(s.time, s.step) for s in split] == [(s.time, s.step) for s in whole]
    assert torch.equal(final["scalar"], whole[-1].state["scalar"])
    for one, other in zip(split, whole, strict=True):
        for key, tensor in other.term_states["transport"]["counter"].items():
            assert torch.equal(one.term_states["transport"]["counter"][key], tensor)
    for key, tensor in whole_counter.term_state.items():
        assert torch.equal(resumed.term_state[key], tensor)
    with h5py.File(tmp_path / "whole" / "time_series.h5") as series:
        whole_count = read_dataset(series, "count")
    with h5py.File(tmp_path / "split" / "time_series.h5") as series:
        split_count = read_dataset(series, "count")
    assert torch.equal(split_count, whole_count)


def test_resume_with_a_term_state_missing_from_the_snapshot_raises(
    tmp_path: Path,
) -> None:
    mesh = make_mesh()
    terms = [Diffusion(mesh, "scalar", 0.1)]
    make_simulation(mesh, terms, Outputs(tmp_path, INTERVAL)).run(
        initial_state(mesh), 0.6
    )
    before = {path.name: path.read_bytes() for path in tmp_path.iterdir()}
    simulation = make_simulation(mesh, [Counter()], Outputs(tmp_path, INTERVAL))

    with pytest.raises(ValueError, match="transport/counter.*no term state"):
        simulation.resume(1.2)

    assert {path.name: path.read_bytes() for path in tmp_path.iterdir()} == before


def test_resume_with_a_term_state_no_term_claims_raises(tmp_path: Path) -> None:
    mesh = make_mesh()
    make_simulation(mesh, [Counter()], Outputs(tmp_path, INTERVAL)).run(
        initial_state(mesh), 0.6
    )
    before = {path.name: path.read_bytes() for path in tmp_path.iterdir()}
    terms = [Diffusion(mesh, "scalar", 0.1)]
    simulation = make_simulation(mesh, terms, Outputs(tmp_path, INTERVAL))

    with pytest.raises(ValueError, match="transport/counter.*no term claims"):
        simulation.resume(1.2)

    assert {path.name: path.read_bytes() for path in tmp_path.iterdir()} == before


class CounterWithoutAdvance(StatefulTerm):
    @property
    @override
    def name(self) -> str:
        return "counter"

    @property
    @override
    def reads(self) -> Mapping[str, tuple[int, ...]]:
        return {"scalar": ()}

    @property
    @override
    def term_state(self) -> Mapping[str, torch.Tensor]:
        return {}

    @override
    def load(self, term_state: Mapping[str, torch.Tensor]) -> None:
        pass

    @override
    def reset(self) -> None:
        pass

    @override
    def contribution(self, state: State, time: float) -> torch.Tensor:
        return torch.zeros_like(state["scalar"])


class DiffusionWithoutMultiplier(LinearTerm):
    @property
    @override
    def name(self) -> str:
        return "diffusion"

    @property
    @override
    def reads(self) -> Mapping[str, tuple[int, ...]]:
        return {"scalar": ()}


def build(term_class: type[Term]) -> Term:
    return term_class()


@pytest.mark.parametrize(
    "term_class", [CounterWithoutAdvance, DiffusionWithoutMultiplier]
)
def test_a_term_missing_an_abstract_method_raises_at_instantiation(
    term_class: type[Term],
) -> None:
    with pytest.raises(TypeError, match="abstract"):
        build(term_class)
