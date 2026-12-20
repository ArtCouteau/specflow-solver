import logging
import math
import re
from pathlib import Path

import h5py
import pytest
import torch

from specflow.equation import Equation
from specflow.integrators import (
    IFRK4,
    LANDING_TOLERANCE,
    RK4,
    CFLLimiter,
    DiffusionLimiter,
    Integrator,
)
from specflow.mesh import Mesh
from specflow.numerics.dealiasing import TwoThirdsRule
from specflow.numerics.distributions import histogram
from specflow.numerics.spectral import Project, SphericalMask, ToPhysical
from specflow.outputs import Diagnostics, Outputs, Restart, gather
from specflow.run_info import RunInfo
from specflow.physics import flows
from specflow.physics.energetics import Enstrophy, KineticEnergy
from specflow.graph.expressions import Argument, Capture, Constant
from specflow.graph.plan import evaluate
from specflow.graph.requests import Request, component_coordinate
from specflow.graph.state import State
from specflow.physics.kinematics import CFLNumber, StrainRateTensorPhysical
from specflow.physics.rheology import CarreauViscosityPhysical
from specflow.simulation import Simulation
from specflow.snapshots import Snapshot, snapshot_paths, snapshots
from specflow.terms import (
    AdvectionDivergenceFormVector,
    Diffusion,
    StressClosureCarreau,
)

POINTS = 16
LENGTH = 1.0
VELOCITY = "velocity"
VISCOSITY = 0.025
MEAN_FLOW = (0.5, 0.25)
TARGET = 0.45
DIFFUSION_TARGET = 0.1
INITIAL = 1e-3
INTERVAL = 0.25
INTERVALS = (0.1, 0.15)


def make_mesh() -> Mesh:
    return Mesh(POINTS, LENGTH, 2)


def make_integrator() -> Integrator:
    return IFRK4(INITIAL, [CFLLimiter(Argument(VELOCITY), TARGET)])


def make_simulation(mesh: Mesh, integrator: Integrator | None = None) -> Simulation:
    terms = [
        Diffusion(VISCOSITY),
        AdvectionDivergenceFormVector(
            TwoThirdsRule, variable=VELOCITY, velocity=VELOCITY
        ),
    ]
    equation = Equation(VELOCITY, terms, projection=Project)
    integrator = make_integrator() if integrator is None else integrator
    return Simulation(mesh, [equation], integrator)


def taylor_green_with_mean_flow(mesh: Mesh) -> dict[str, torch.Tensor]:
    velocity_physical = flows.taylor_green_2d_physical(mesh, VISCOSITY, 0.0)
    mean = torch.tensor(MEAN_FLOW, dtype=mesh.dtype).reshape(2, 1, 1)
    velocity_spectral = mesh.decomposition.to_spectral(velocity_physical + mean)
    return {VELOCITY: velocity_spectral}


def cfl_number(mesh: Mesh, snapshot: Snapshot) -> float:
    velocity_physical = mesh.decomposition.to_physical(snapshot.state[VELOCITY])
    speed = velocity_physical.abs().sum(dim=0).max().item()
    return snapshot.time_step * speed / mesh.spacing


def restarts(mesh: Mesh, directory: Path) -> list[Snapshot]:
    return list(snapshots(directory, mesh))


def no_outputs(directory: Path) -> Outputs:
    return Outputs(directory, RunInfo({}), [])


def restart_outputs(directory: Path) -> Outputs:
    return Outputs(directory, RunInfo({}), [Restart(INTERVAL)])


def test_the_cfl_number_reaches_its_target(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    mesh = make_mesh()
    integrator = make_integrator()
    simulation = make_simulation(mesh, integrator)
    simulation.log_every = 3

    with caplog.at_level(logging.INFO, logger="specflow"):
        simulation.run(
            taylor_green_with_mean_flow(mesh),
            1,
            restart_outputs(tmp_path),
        )
        with_outputs = progress_lines(caplog)
        caplog.clear()
        bare = make_simulation(mesh, make_integrator())
        bare.log_every = 3
        bare.run(taylor_green_with_mean_flow(mesh), 1, no_outputs(tmp_path / "bare"))
        without_outputs = progress_lines(caplog)

    written = restarts(mesh, tmp_path)
    steps = written[-1].step
    assert len(with_outputs) == len(without_outputs) == steps // 3
    assert written[0].time_step == INITIAL
    for snapshot in written[1:]:
        assert math.isclose(cfl_number(mesh, snapshot), TARGET, rel_tol=1e-12)
    assert math.isclose(integrator.limits["cfl"].value, TARGET, rel_tol=1e-12)


def progress_lines(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [m for m in caplog.messages if m.startswith("Step:")]


def test_the_progress_is_one_aligned_block(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    mesh = make_mesh()
    integrator = make_integrator()

    with caplog.at_level(logging.INFO, logger="specflow"):
        simulation = make_simulation(mesh, integrator)
        assert simulation.log_every == 100
        simulation.log_every = 3
        simulation.run(taylor_green_with_mean_flow(mesh), 1, no_outputs(tmp_path))

    plans = {m.split(":")[0] for m in caplog.messages if m.startswith("Plan ")}
    assert plans == {"Plan step", "Plan limiter_rates"}
    lines = progress_lines(caplog)[-1].split("\n")
    labels = [line.split(":")[0] for line in lines]
    assert labels == ["Step", "Time", "Time step", *integrator.limits, "Per step"]
    assert lines[2].endswith(f", set by {integrator.proposed_by}")
    columns = {len(line) - len(line.split(":", 1)[1].lstrip()) for line in lines}
    assert len(columns) == 1


def test_a_run_opens_its_log_with_a_sentence_and_its_run_info(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    mesh = make_mesh()
    outputs = Outputs(
        tmp_path, RunInfo({"fluid": {"viscosity": VISCOSITY}}), [Restart(INTERVAL)]
    )
    runs = {
        "fresh": lambda: make_simulation(mesh).run(
            taylor_green_with_mean_flow(mesh), 0.5, outputs
        ),
        "resumed": lambda: make_simulation(mesh).resume(1, 0.75, outputs),
        "without outputs": lambda: make_simulation(mesh).run(
            taylor_green_with_mean_flow(mesh),
            0.5,
            Outputs(tmp_path / "without outputs", outputs.run_info, []),
        ),
    }

    for kind, launch in runs.items():
        caplog.clear()
        with caplog.at_level(logging.INFO, logger="specflow"):
            launch()
        end = next(
            index
            for index, message in enumerate(caplog.messages)
            if message.startswith("The run reached")
        )
        starts = [m for m in caplog.messages[:end] if m.startswith("Start")]
        assert len(starts) == 1
        sentence, *lines = starts[0].split("\n")
        state = "resumed" if kind == "resumed" else "fresh"
        assert re.fullmatch(
            rf"Starting a {state} run of \S+( at commit [0-9a-f]+)?\.", sentence
        )
        rows = [line.split() for line in lines]
        assert rows[0] == ["group", "name", "value"]
        assert ["mesh", "points", f"{POINTS}"] in rows
        assert ["mesh", "dtype", "float64"] in rows
        assert ["fluid", "viscosity", f"{VISCOSITY:g}"] in rows


def test_the_end_of_a_run_is_one_record(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    mesh = make_mesh()
    simulation = make_simulation(mesh, make_integrator())
    simulation.timed = True

    with caplog.at_level(logging.INFO, logger="specflow"):
        simulation.run(taylor_green_with_mean_flow(mesh), 1, no_outputs(tmp_path))

    ends = [m for m in caplog.messages if m.startswith("The run reached")]
    assert len(ends) == 1
    sentence, header, *_ = ends[0].split("\n")
    assert re.fullmatch(
        r"The run reached t = 1 after \d+ steps in \d+:\d\d:\d\d\.", sentence
    )
    assert header.split() == ["plan", "evaluations", "time", "(s)", "share"]
    assert not any(m.startswith("plan ") for m in caplog.messages)


def test_a_time_series_records_the_cfl_number_at_the_proposed_time_step(
    tmp_path: Path,
) -> None:
    mesh = make_mesh()
    integrator = make_integrator()
    simulation = make_simulation(mesh, integrator)
    cfl = CFLNumber(simulation.state[VELOCITY], integrator.proposed_time_step)
    outputs = Outputs(
        tmp_path, RunInfo({}), [Diagnostics({"cfl": cfl}, INTERVAL), Restart(INTERVAL)]
    )

    simulation.run(taylor_green_with_mean_flow(mesh), 1, outputs)
    gather(tmp_path, "cfl.h5", ["cfl"])

    recorded = read_dataset(tmp_path / "cfl.h5", "cfl")
    expected = [cfl_number(mesh, snapshot) for snapshot in restarts(mesh, tmp_path)]
    torch.testing.assert_close(
        recorded, torch.tensor(expected, dtype=torch.float64), rtol=1e-12, atol=0
    )


def read_dataset(path: Path, name: str) -> torch.Tensor:
    with h5py.File(path, "r") as series:
        dataset = series[name]
        assert isinstance(dataset, h5py.Dataset)
        return torch.as_tensor(dataset[()])


def test_each_output_lands_on_the_multiples_of_its_interval(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    mesh = make_mesh()
    simulation = make_simulation(mesh)
    velocity = simulation.state[VELOCITY]
    energies = {
        "kinetic_energy": KineticEnergy(velocity),
        "velocity_counts": histogram(
            ToPhysical(velocity),
            2.0,
            4,
            "velocity",
            "$u_i$",
            (component_coordinate(2),),
        ),
    }
    outputs = Outputs(
        tmp_path,
        RunInfo({}),
        [
            Diagnostics(energies, INTERVALS[0]),
            Diagnostics({"enstrophy": Enstrophy(velocity)}, INTERVALS[1]),
            Restart(INTERVAL),
        ],
    )

    simulation.run(taylor_green_with_mean_flow(mesh), 1, outputs)

    assert len(snapshot_paths(tmp_path)) == 15
    restart_times = [snapshot.time for snapshot in restarts(mesh, tmp_path)]
    assert restart_times == pytest.approx([0, 0.25, 0.5, 0.75, 1], abs=1e-12)
    with pytest.raises(FileExistsError):
        simulation.run(taylor_green_with_mean_flow(mesh), 1, outputs)
    files = {
        "energies": ["kinetic_energy", "velocity_counts"],
        "enstrophies": ["enstrophy"],
    }
    for (name, paths), interval, rows in zip(files.items(), INTERVALS, (11, 7)):
        gather(tmp_path, f"{name}.h5", paths)
        times = read_dataset(tmp_path / f"{name}.h5", "time")
        expected = torch.arange(len(times), dtype=torch.float64) * interval
        assert len(times) == rows
        torch.testing.assert_close(
            times, expected, rtol=0, atol=LANDING_TOLERANCE * interval
        )
    caplog.clear()
    with caplog.at_level(logging.INFO, logger="specflow"):
        gather(tmp_path, "both.h5", ["kinetic_energy", "velocity_counts", "enstrophy"])
    both = read_dataset(tmp_path / "both.h5", "time")
    torch.testing.assert_close(
        both, torch.tensor([0, 0.3, 0.6, 0.9], dtype=torch.float64), rtol=0, atol=1e-10
    )
    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 10
    assert caplog.messages[-1] == "Gathered both.h5 from 4 of 15 snapshots."
    with h5py.File(tmp_path / "both.h5", "r") as series:
        edges = series["velocity_counts"].attrs["edges"]
    torch.testing.assert_close(
        torch.as_tensor(edges), torch.linspace(-2.0, 2.0, 5, dtype=torch.float64)
    )
    last = snapshot_paths(tmp_path)[-1]
    for path in (last / "diagnostics.h5", last / "state.h5"):
        with path.open("r+b") as file:
            file.truncate(path.stat().st_size // 2)
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        gather(tmp_path, "energies.h5", files["energies"])
        written = restarts(mesh, tmp_path)
    assert len(read_dataset(tmp_path / "energies.h5", "time")) == 10
    assert len(written) == 4
    assert len([message for message in caplog.messages if last.name in message]) == 2


def test_a_non_finite_diagnostic_stops_the_run_at_its_first_output_time(
    tmp_path: Path,
) -> None:
    mesh = make_mesh()
    simulation = make_simulation(mesh)
    blowing = {
        "blowing_up": Request(
            1.0 / (simulation.state["time"] - 2 * INTERVALS[0]), "$b$"
        )
    }
    outputs = Outputs(tmp_path, RunInfo({}), [Diagnostics(blowing, INTERVALS[0])])

    with pytest.raises(FloatingPointError, match="blowing_up"):
        simulation.run(taylor_green_with_mean_flow(mesh), 1, outputs)

    assert [folder.name for folder in snapshot_paths(tmp_path)] == ["000000", "000001"]


def test_the_diffusion_number_reaches_its_target_under_rk4(tmp_path: Path) -> None:
    mesh = make_mesh()
    diffusion = Diffusion(VISCOSITY)
    integrator = RK4(INITIAL, [DiffusionLimiter(Constant(VISCOSITY), DIFFUSION_TARGET)])
    terms = [
        diffusion,
        AdvectionDivergenceFormVector(
            TwoThirdsRule, variable=VELOCITY, velocity=VELOCITY
        ),
    ]
    equation = Equation(VELOCITY, terms, projection=Project)
    simulation = Simulation(mesh, [equation], integrator)

    simulation.run(taylor_green_with_mean_flow(mesh), 1, restart_outputs(tmp_path))

    written = restarts(mesh, tmp_path)
    assert written[0].time_step == INITIAL
    for snapshot in written[1:]:
        number = snapshot.time_step * VISCOSITY / mesh.spacing**2
        assert math.isclose(number, DIFFUSION_TARGET, rel_tol=1e-12)
    assert math.isclose(
        integrator.limits["diffusion"].value, DIFFUSION_TARGET, rel_tol=1e-12
    )


def test_the_diffusion_number_of_carreau_reaches_its_target_under_ifrk4(
    tmp_path: Path,
) -> None:
    mesh = make_mesh()
    closure = StressClosureCarreau(
        velocity=VELOCITY,
        zero_shear_viscosity=2.0,
        infinite_shear_viscosity=VISCOSITY,
        time_constant=1.0,
        power_index=0.5,
        filter_spectral=SphericalMask(TwoThirdsRule.radius),
    )
    terms = [
        Diffusion(VISCOSITY),
        AdvectionDivergenceFormVector(
            TwoThirdsRule, variable=VELOCITY, velocity=VELOCITY
        ),
        closure,
    ]
    equation = Equation(VELOCITY, terms, projection=Project)
    arguments = State(mesh, [VELOCITY])
    diffusivity = Constant(VISCOSITY) + closure.viscosity_physical(arguments[VELOCITY])
    integrator = IFRK4(INITIAL, [DiffusionLimiter(diffusivity, DIFFUSION_TARGET)])
    simulation = Simulation(mesh, [equation], integrator)

    simulation.run(
        taylor_green_with_mean_flow(mesh),
        INTERVAL,
        restart_outputs(tmp_path),
    )

    written = restarts(mesh, tmp_path)
    assert written[0].time_step == INITIAL
    for snapshot in written[1:]:
        strain_physical = StrainRateTensorPhysical(
            Capture(VELOCITY, snapshot.state[VELOCITY])
        )
        excess = CarreauViscosityPhysical(strain_physical, 2.0, VISCOSITY, 1.0, 0.5)
        peak = evaluate(VISCOSITY + excess, mesh).max().item()
        number = snapshot.time_step * peak / mesh.spacing**2
        assert math.isclose(number, DIFFUSION_TARGET, rel_tol=1e-12)
