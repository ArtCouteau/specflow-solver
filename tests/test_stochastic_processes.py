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
from specflow.processing.diagnostics import contribution_spectral
from specflow.processing.evaluation import apply
from specflow.simulation import Simulation
from specflow.stochastic import OrnsteinUhlenbeckProcess, StochasticProcess
from specflow.terms import Diffusion, NonlinearTerm, State, Term

POINTS = 8
TIME_STEP = 0.25
INTERVAL = 0.6
CORRELATION_TIME = 0.5
DEVIATION = 0.7
SEED = 3


class Counter(StochasticProcess):
    """Counts its advances in its first value and their time in its second."""

    def __init__(self, name: str = "counter") -> None:
        super().__init__(name, 2, torch.float64, SEED)

    @override
    def _draw_initial(self) -> None:
        self.values.zero_()

    @override
    def advance(self, time_step: float) -> None:
        self.values[0] += 1
        self.values[1] += time_step


class Counted(NonlinearTerm):
    """Adds the count of its counter to the mean of the scalar."""

    def __init__(self, counter: Counter, name: str = "counted") -> None:
        self._counter = counter
        self._name = name

    @property
    @override
    def name(self) -> str:
        return self._name

    @property
    @override
    def reads(self) -> Mapping[str, tuple[int, ...]]:
        return {"scalar": ()}

    @property
    @override
    def stochastic_processes(self) -> Sequence[StochasticProcess]:
        return (self._counter,)

    @override
    def contribution(self, state: State, time: float) -> torch.Tensor:
        contribution = torch.zeros_like(state["scalar"])
        contribution[..., 0] = self._counter.values[0]
        return contribution


def make_mesh() -> Mesh:
    return Mesh(POINTS, 2 * math.pi, 1, SerialDecomposition(POINTS, 1))


def make_simulation(
    mesh: Mesh, terms: Sequence[Term], outputs: Outputs | None = None
) -> Simulation:
    equation = Equation("transport", "scalar", terms)
    return Simulation(mesh, [equation], IFRK4(FixedTimeStep(TIME_STEP)), outputs)


def counter_outputs(path: Path) -> Outputs:
    count = apply(contribution_spectral, equation="transport", term="counted")
    return Outputs(path, INTERVAL, {"count": count})


def initial_state(mesh: Mesh) -> dict[str, torch.Tensor]:
    return {"scalar": torch.zeros(mesh.spectral_shape, dtype=mesh.complex_dtype)}


def snapshots(directory: Path, mesh: Mesh) -> list[Snapshot]:
    paths = sorted(directory.glob("snapshot_*.h5"))
    return [load_snapshot(path, mesh) for path in paths]


def read_dataset(file: h5py.File, name: str) -> torch.Tensor:
    dataset = file[name]
    assert isinstance(dataset, h5py.Dataset)
    return torch.as_tensor(dataset[()])


def read_time_series(directory: Path) -> dict[str, torch.Tensor]:
    with h5py.File(directory / "time_series.h5", "r") as series:
        return {
            name: read_dataset(series, name)
            for name in map(str, series)
            if name != "commit"
        }


def make_process(
    numel: int = 6, seed: int = SEED, dtype: torch.dtype = torch.float64
) -> OrnsteinUhlenbeckProcess:
    return OrnsteinUhlenbeckProcess(
        "forcing", numel, dtype, seed, CORRELATION_TIME, DEVIATION
    )


def test_a_process_is_frozen_over_a_step_and_advanced_once_after_it() -> None:
    mesh = make_mesh()
    counter = Counter()

    final = make_simulation(mesh, [Counted(counter)]).run(initial_state(mesh), 1.0)

    assert math.isclose(final["scalar"][0].real.item(), TIME_STEP * 6, rel_tol=1e-15)
    assert torch.equal(counter.values, torch.tensor([4.0, 1.0], dtype=torch.float64))


def test_a_process_read_by_two_terms_is_advanced_once_per_step() -> None:
    mesh = make_mesh()
    counter = Counter()
    terms = [Counted(counter, "first"), Counted(counter, "second")]

    make_simulation(mesh, terms).run(initial_state(mesh), 1.0)

    assert torch.equal(counter.values, torch.tensor([4.0, 1.0], dtype=torch.float64))


def test_a_snapshot_holds_the_process_of_its_own_time(tmp_path: Path) -> None:
    mesh = make_mesh()
    counter = Counter()
    outputs = Outputs(tmp_path, INTERVAL)

    make_simulation(mesh, [Counted(counter)], outputs).run(initial_state(mesh), 1.5)

    written = snapshots(tmp_path, mesh)
    assert [s.time for s in written] == [0.0, 0.6, 1.2, 1.5]
    assert [s.step for s in written] == [0, 3, 6, 8]
    for snapshot in written:
        count, elapsed = snapshot.stochastic_processes["counter"]["values"].tolist()
        assert count == snapshot.step
        assert math.isclose(elapsed, snapshot.time, rel_tol=1e-14)


def test_the_online_pass_sees_the_process_of_its_own_step(tmp_path: Path) -> None:
    mesh = make_mesh()
    outputs = counter_outputs(tmp_path)

    make_simulation(mesh, [Counted(Counter())], outputs).run(initial_state(mesh), 1.5)

    series = read_time_series(tmp_path)
    assert series["step"].tolist() == list(range(9))
    assert series["count"][:, 0].real.tolist() == list(range(9))


def test_run_starts_the_processes_so_that_a_rerun_restarts() -> None:
    mesh = make_mesh()
    counter = Counter()
    simulation = make_simulation(mesh, [Counted(counter)])
    first = simulation.run(initial_state(mesh), 1.0)

    second = simulation.run(initial_state(mesh), 1.0)

    assert torch.equal(second["scalar"], first["scalar"])
    assert torch.equal(counter.values, torch.tensor([4.0, 1.0], dtype=torch.float64))


def test_each_snapshot_holds_the_process_under_its_name(tmp_path: Path) -> None:
    mesh = make_mesh()
    counter = Counter()
    outputs = Outputs(tmp_path, INTERVAL)

    make_simulation(mesh, [Counted(counter)], outputs).run(initial_state(mesh), 1.5)

    for index, step in enumerate([0, 3, 6, 8]):
        path = tmp_path / f"snapshot_{index:06d}.h5"
        with h5py.File(path) as snapshot:
            assert "terms" not in snapshot
            stored = read_dataset(snapshot, "stochastic_processes/counter/values")
        loaded = load_snapshot(path, mesh).stochastic_processes
        assert stored[0].item() == step
        assert loaded.keys() == {"counter"}
        assert loaded["counter"].keys() == {"values", "generator"}
        assert loaded["counter"]["values"][0].item() == step


def test_a_snapshot_without_processes_loads_none(tmp_path: Path) -> None:
    mesh = make_mesh()
    terms = [Diffusion(mesh, "scalar", 0.1)]

    make_simulation(mesh, terms, Outputs(tmp_path, INTERVAL)).run(
        initial_state(mesh), 0.0
    )

    path = tmp_path / "snapshot_000000.h5"
    with h5py.File(path) as snapshot:
        assert "stochastic_processes" not in snapshot
    assert load_snapshot(path, mesh).stochastic_processes == {}


def test_a_resumed_run_reproduces_the_uninterrupted_one(tmp_path: Path) -> None:
    mesh = make_mesh()
    whole_counter = Counter()
    make_simulation(
        mesh,
        [Counted(whole_counter)],
        counter_outputs(tmp_path / "whole"),
    ).run(initial_state(mesh), 1.5)
    first = Counter()
    make_simulation(mesh, [Counted(first)], counter_outputs(tmp_path / "split")).run(
        initial_state(mesh), 0.6
    )

    resumed = Counter()
    final = make_simulation(
        mesh, [Counted(resumed)], counter_outputs(tmp_path / "split")
    ).resume(1.5)

    whole = snapshots(tmp_path / "whole", mesh)
    split = snapshots(tmp_path / "split", mesh)
    assert [(s.time, s.step) for s in split] == [(s.time, s.step) for s in whole]
    assert torch.equal(final["scalar"], whole[-1].state["scalar"])
    for one, other in zip(split, whole, strict=True):
        for key, tensor in other.stochastic_processes["counter"].items():
            assert torch.equal(one.stochastic_processes["counter"][key], tensor)
    assert torch.equal(resumed.values, whole_counter.values)
    whole_series = read_time_series(tmp_path / "whole")
    split_series = read_time_series(tmp_path / "split")
    assert whole_series.keys() == split_series.keys()
    for name, column in whole_series.items():
        assert torch.equal(split_series[name], column)


def test_the_values_are_real_and_on_the_cpu() -> None:
    process = make_process(dtype=torch.float32)

    assert process.name == "forcing"
    assert process.values.shape == (6,)
    assert process.values.dtype == torch.float32
    assert process.values.device.type == "cpu"
    assert process.saved.keys() == {"values", "generator"}


@pytest.mark.parametrize("time_step", [None, 0.01, 0.5, 5.0])
def test_the_steady_variance_is_the_deviation_squared(
    time_step: float | None,
) -> None:
    process = make_process(numel=40000)
    if time_step is not None:
        process.advance(time_step)

    values = process.values

    error = values.square().std() / math.sqrt(values.numel())
    assert abs(values.mean().item()) <= 3 * DEVIATION / math.sqrt(values.numel())
    assert abs(values.square().mean().item() - DEVIATION**2) <= 3 * error.item()


@pytest.mark.parametrize("substeps", [1, 2, 5])
def test_the_lag_correlation_is_exact_whatever_the_time_step(substeps: int) -> None:
    process = make_process(numel=40000)
    lag = 0.4
    before = process.values.clone()

    for _ in range(substeps):
        process.advance(lag / substeps)

    products = before * process.values / DEVIATION**2
    error = products.std() / math.sqrt(products.numel())
    expected = math.exp(-lag / CORRELATION_TIME)
    assert abs(products.mean().item() - expected) <= 3 * error.item()


def test_start_restarts_from_the_initial_draw() -> None:
    process = make_process()
    initial = {key: t.clone() for key, t in process.saved.items()}
    process.advance(0.1)

    process.start()

    for key, tensor in initial.items():
        assert torch.equal(process.saved[key], tensor)


def test_resume_continues_the_sequence_of_another_process() -> None:
    source = make_process()
    source.advance(0.1)
    target = make_process(seed=SEED + 1)
    saved = {key: t.clone() for key, t in source.saved.items()}

    target.resume(saved)
    saved["values"].zero_()
    source.advance(0.2)
    target.advance(0.2)

    for key, tensor in source.saved.items():
        assert torch.equal(target.saved[key], tensor)


def test_an_equation_lists_each_process_its_terms_read_once() -> None:
    mesh = make_mesh()
    counter = Counter()
    terms = [
        Diffusion(mesh, "scalar", 0.1),
        Counted(counter, "first"),
        Counted(counter, "second"),
    ]

    equation = Equation("transport", "scalar", terms)

    assert equation.stochastic_processes == (counter,)
