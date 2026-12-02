import logging
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import override

import pytest
import torch

from specflow import flows
from specflow.dealiasing import TwoThirdsDealiasing
from specflow.decomposition import SerialDecomposition
from specflow.equation import Equation
from specflow.integrators import IFRK4, CFLTimeStep
from specflow.mesh import Mesh
from specflow.outputs import Outputs, Snapshot, load_snapshot
from specflow.simulation import Simulation
from specflow.stochastic import StochasticProcess
from specflow.terms import Diffusion, DivergenceAdvection, NonlinearTerm, State

POINTS = 16
LENGTH = 1.0
VISCOSITY = 0.025
MEAN_FLOW = (0.5, 0.25)
TARGET = 0.45
INITIAL = 1e-3
INTERVAL = 0.25


def make_mesh() -> Mesh:
    return Mesh(POINTS, LENGTH, 2, SerialDecomposition(POINTS, 2))


def make_simulation(
    mesh: Mesh, outputs: Outputs | None, initial: float = INITIAL
) -> Simulation:
    terms = [
        Diffusion(mesh, "velocity", VISCOSITY, components=(2,)),
        DivergenceAdvection(mesh, TwoThirdsDealiasing(mesh), "velocity"),
    ]
    equation = Equation("momentum", "velocity", terms, projection=mesh.project)
    controller = CFLTimeStep(mesh, "velocity", TARGET, initial)
    return Simulation(mesh, [equation], IFRK4(controller), outputs)


def taylor_green_with_mean_flow(mesh: Mesh) -> dict[str, torch.Tensor]:
    velocity_physical = flows.taylor_green_2d_physical(mesh, VISCOSITY, 0.0)
    mean = torch.tensor(MEAN_FLOW, dtype=mesh.dtype).reshape(2, 1, 1)
    return {"velocity": mesh.decomposition.to_spectral(velocity_physical + mean)}


def cfl_number(mesh: Mesh, snapshot: Snapshot) -> float:
    velocity_physical = mesh.decomposition.to_physical(snapshot.state["velocity"])
    speed = velocity_physical.abs().sum(dim=0).max().item()
    return snapshot.time_step * speed / mesh.spacing


def snapshots(mesh: Mesh, directory: Path) -> list[Snapshot]:
    return [load_snapshot(p, mesh) for p in sorted(directory.glob("snapshot_*.h5"))]


def test_the_cfl_number_reaches_its_target(tmp_path: Path) -> None:
    mesh = make_mesh()

    make_simulation(
        mesh, Outputs(tmp_path, INTERVAL, state_in_every_snapshot=True)
    ).run(taylor_green_with_mean_flow(mesh), 1)

    written = snapshots(mesh, tmp_path)
    assert written[0].time_step == INITIAL
    for snapshot in written[1:]:
        assert math.isclose(cfl_number(mesh, snapshot), TARGET, rel_tol=1e-12)


def test_each_info_line_holds_the_cfl_number(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    mesh = make_mesh()
    simulation = make_simulation(
        mesh, Outputs(tmp_path, INTERVAL, state_in_every_snapshot=True)
    )

    with caplog.at_level(logging.INFO, logger="specflow"):
        simulation.run(taylor_green_with_mean_flow(mesh), 1)

    written = snapshots(mesh, tmp_path)
    info = [r.getMessage() for r in caplog.records if r.levelno == logging.INFO]
    assert len(info) == len(written)
    for message, snapshot in zip(info, written, strict=True):
        assert f"CFL {cfl_number(mesh, snapshot):.3g}," in message


def uniform_flow(mesh: Mesh, velocity: tuple[float, float]) -> dict[str, torch.Tensor]:
    velocity_physical = torch.tensor(velocity, dtype=mesh.dtype).reshape(2, 1, 1)
    velocity_physical = velocity_physical.expand(2, *mesh.physical_shape)
    return {"velocity": mesh.decomposition.to_spectral(velocity_physical)}


def mean_flow_speed(mesh: Mesh) -> float:
    return sum(abs(component) for component in MEAN_FLOW) / mesh.spacing


def test_shortened_steps_never_become_the_controllers_time_step(
    tmp_path: Path,
) -> None:
    mesh = make_mesh()
    speed = mean_flow_speed(mesh)

    make_simulation(
        mesh, Outputs(tmp_path, INTERVAL, state_in_every_snapshot=True)
    ).run(uniform_flow(mesh, MEAN_FLOW), 1)

    written = snapshots(mesh, tmp_path)
    assert [snapshot.time for snapshot in written] == [0.0, 0.25, 0.5, 0.75, 1.0]
    assert [snapshot.step for snapshot in written] == [0, 22, 29, 36, 43]
    for snapshot in written:
        expected = min(INITIAL * 1.2**snapshot.step, TARGET / speed)
        assert math.isclose(snapshot.time_step, expected, rel_tol=1e-12)


def test_a_fluid_at_rest_grows_the_time_step_by_the_maximum_growth(
    tmp_path: Path,
) -> None:
    mesh = make_mesh()

    make_simulation(
        mesh, Outputs(tmp_path, INTERVAL, state_in_every_snapshot=True)
    ).run(uniform_flow(mesh, (0.0, 0.0)), 0.5)

    for snapshot in snapshots(mesh, tmp_path):
        expected = INITIAL * 1.2**snapshot.step
        assert math.isclose(snapshot.time_step, expected, rel_tol=1e-12)


def test_a_resumed_run_reproduces_the_uninterrupted_run(tmp_path: Path) -> None:
    mesh = make_mesh()
    initial = taylor_green_with_mean_flow(mesh)
    interval = 0.05
    whole_outputs = Outputs(tmp_path / "whole", interval, state_in_every_snapshot=True)
    make_simulation(mesh, whole_outputs).run(initial, 0.25)
    make_simulation(
        mesh, Outputs(tmp_path / "split", interval, state_in_every_snapshot=True)
    ).run(initial, 0.05)

    outputs = Outputs(tmp_path / "split", interval, state_in_every_snapshot=True)
    latest = outputs.latest_snapshot(mesh)
    final = make_simulation(mesh, outputs).resume(0.25)

    whole = snapshots(mesh, tmp_path / "whole")
    split = snapshots(mesh, tmp_path / "split")
    assert cfl_number(mesh, latest) < TARGET
    assert latest.time_step != INITIAL
    assert [(s.time, s.step, s.time_step) for s in split] == [
        (s.time, s.step, s.time_step) for s in whole
    ]
    assert torch.equal(final["velocity"], whole[-1].state["velocity"])


def test_a_reused_controller_restarts_from_its_initial_time_step(
    tmp_path: Path,
) -> None:
    mesh = make_mesh()
    initial = taylor_green_with_mean_flow(mesh)
    first = make_simulation(
        mesh, Outputs(tmp_path / "first", INTERVAL, state_in_every_snapshot=True)
    )
    first.run(initial, 0.5)
    second = Simulation(
        mesh,
        first.equations,
        first.integrator,
        Outputs(tmp_path / "second", INTERVAL, state_in_every_snapshot=True),
    )

    second.run(initial, 0.5)

    assert [
        (s.time, s.step, s.time_step) for s in snapshots(mesh, tmp_path / "second")
    ] == [(s.time, s.step, s.time_step) for s in snapshots(mesh, tmp_path / "first")]


class BlowingUp(NonlinearTerm):
    def __init__(self, after: float) -> None:
        self.after = after

    @property
    @override
    def name(self) -> str:
        return "blowing up"

    @property
    @override
    def reads(self) -> Mapping[str, tuple[int, ...]]:
        return {"velocity": (2,)}

    @property
    @override
    def stochastic_processes(self) -> Sequence[StochasticProcess]:
        return ()

    @override
    def contribution(self, state: State, time: float) -> torch.Tensor:
        value = math.nan if time > self.after else 0.0
        return torch.full_like(state["velocity"], value)


def test_a_non_finite_cfl_number_raises_with_its_step_and_time() -> None:
    mesh = make_mesh()
    speed = mean_flow_speed(mesh)
    equation = Equation(
        "momentum", "velocity", [BlowingUp(after=0.31)], projection=mesh.project
    )
    controller = CFLTimeStep(mesh, "velocity", TARGET, TARGET / speed)
    simulation = Simulation(mesh, [equation], IFRK4(controller))

    with pytest.raises(FloatingPointError, match="CFL number.*step 9, time 0.3375"):
        simulation.run(uniform_flow(mesh, MEAN_FLOW), 1)


@pytest.mark.parametrize(
    ("target", "initial", "max_growth", "message"),
    [
        (0.0, INITIAL, 1.2, "target"),
        (math.inf, INITIAL, 1.2, "target"),
        (TARGET, -INITIAL, 1.2, "initial time step"),
        (TARGET, math.nan, 1.2, "initial time step"),
        (TARGET, INITIAL, 0.9, "max growth"),
        (TARGET, INITIAL, math.inf, "max growth"),
    ],
)
def test_invalid_cfl_time_step_parameters_raise(
    target: float, initial: float, max_growth: float, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        CFLTimeStep(make_mesh(), "velocity", target, initial, max_growth)


@pytest.mark.parametrize("initial", [0.0, -INITIAL, math.inf, math.nan])
def test_reset_with_an_initial_time_step_not_positive_and_finite_raises(
    initial: float,
) -> None:
    controller = CFLTimeStep(make_mesh(), "velocity", TARGET, INITIAL)

    with pytest.raises(ValueError, match="initial time step"):
        controller.reset(initial)
