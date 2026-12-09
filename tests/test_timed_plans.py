import logging
import re
from pathlib import Path

import pytest

from specflow.equation import Equation
from specflow.graph.expressions import Constant
from specflow.graph.plan import Plan
from specflow.integrators import IFRK4, CFLLimiter
from specflow.mesh import Mesh
from specflow.numerics.dealiasing import TwoThirdsProduct
from specflow.numerics.spectral import Project
from specflow.outputs import Outputs, TimeSeries
from specflow.physics import flows
from specflow.physics.energetics import KineticEnergy
from specflow.simulation import Simulation
from specflow.terms import AdvectionDivergenceFormVector, Diffusion

ROW = re.compile(r"^(.+?) \| (\d+) \| ([\d.]+) s \| ([\d.]+) %$")


def make_plan(timed: bool) -> Plan:
    mesh = Mesh(8, 1.0, 2)
    requests = {"three": Constant(1.0) + Constant(2.0)}
    return Plan(requests, mesh, name="sum", timed=timed)


def make_simulation(mesh: Mesh) -> Simulation:
    terms = [
        Diffusion(0.05),
        AdvectionDivergenceFormVector(
            TwoThirdsProduct, variable="velocity", velocity="velocity"
        ),
    ]
    equation = Equation("velocity", terms, projection=Project)
    integrator = IFRK4(0.01, [CFLLimiter("velocity", 0.5)])
    return Simulation(mesh, [equation], integrator)


def run_simulation(simulation: Simulation, mesh: Mesh, directory: Path) -> None:
    velocity = mesh.decomposition.to_spectral(
        flows.taylor_green_2d_physical(mesh, 0.05, 0.0)
    )
    energy = {"kinetic_energy": KineticEnergy(simulation.state["velocity"])}
    outputs = Outputs(directory, 0.1, {"energies": TimeSeries(energy, 0.05)})
    simulation.run({"velocity": velocity}, 0.2, outputs)


def table_messages(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [
        record.getMessage()
        for record in caplog.records
        if "outside plans" in record.getMessage()
    ]


def test_a_timed_plan_counts_its_evaluations_and_their_total_time() -> None:
    plan = make_plan(timed=True)
    for _ in range(3):
        plan.evaluate({})
    assert plan.evaluations == 3
    assert plan.total_time > 0.0


def test_an_untimed_plan_keeps_nothing() -> None:
    plan = make_plan(timed=False)
    plan.evaluate({})
    assert plan.evaluations == 0
    assert plan.total_time == 0.0


def test_a_timed_run_logs_a_table_that_adds_up_to_its_wall_time(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    mesh = Mesh(8, 1.0, 2)
    simulation = make_simulation(mesh)
    simulation.timed = True
    with caplog.at_level(logging.INFO, logger="specflow.simulation"):
        run_simulation(simulation, mesh, tmp_path)
    messages = table_messages(caplog)
    assert len(messages) == 1
    lines = messages[0].splitlines()
    rows: dict[str, tuple[int, float, float]] = {}
    for line in lines:
        match = ROW.match(line)
        if match:
            rows[match[1]] = (int(match[2]), float(match[3]), float(match[4]))
    assert set(rows) == {
        "step",
        "limiter_rates",
        "time series energies",
        "outside plans",
    }
    assert rows["step"][0] > 0
    assert rows["outside plans"][0] == 0
    last = re.fullmatch(r"wall time ([\d.]+) s", lines[-1])
    assert last is not None
    wall = float(last[1])
    assert sum(time for _, time, _ in rows.values()) == pytest.approx(wall, abs=1e-5)
    assert sum(share for _, _, share in rows.values()) == pytest.approx(100.0, abs=0.1)


def test_an_untimed_run_logs_no_table(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    mesh = Mesh(8, 1.0, 2)
    simulation = make_simulation(mesh)
    with caplog.at_level(logging.INFO, logger="specflow"):
        run_simulation(simulation, mesh, tmp_path)
    assert table_messages(caplog) == []
    assert not any("wall time" in record.getMessage() for record in caplog.records)
