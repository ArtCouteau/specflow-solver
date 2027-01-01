import math
from pathlib import Path

import h5py
import pytest
import torch

from fields import make_mesh
from specflow.equation import Equation
from specflow.graph import State
from specflow.graph.plan import Plan
from specflow.graph.requests import Diagnostic
from specflow.integrators import IFRK4
from specflow.mesh import Mesh
from specflow.numerics.dealiasing import TwoThirdsRule
from specflow.numerics.spectral import Project
from specflow.outputs import Diagnostics, Outputs, Restart, gather
from specflow.physics import flows
from specflow.physics.energetics import KineticEnergy
from specflow.physics.spectra import BudgetSpectrum
from specflow.run_info import RunInfo
from specflow.simulation import Simulation
from specflow.snapshots import offline_processes, snapshots
from specflow.terms import (
    AdvectionDivergenceFormVector,
    Diffusion,
    ForcingOrnsteinUhlenbeck,
)

LENGTH = 2 * math.pi
TOLERANCE = 1e-12
ROUND_OFF = 1e-15


def read_time_series(
    directory: Path, name: str = "time_series.h5"
) -> dict[str, torch.Tensor]:
    with h5py.File(directory / name, "r") as series:
        values: dict[str, torch.Tensor] = {}
        for name in map(str, series):
            dataset = series[name]
            assert isinstance(dataset, h5py.Dataset)
            values[name] = torch.as_tensor(dataset[()])
        return values


def make_forcing(mesh: Mesh) -> ForcingOrnsteinUhlenbeck:
    return ForcingOrnsteinUhlenbeck(mesh, 0.5, 0.7, 2.0, 3, name="forcing")


def forced_equation(mesh: Mesh, forcing: ForcingOrnsteinUhlenbeck) -> Equation:
    terms = [
        Diffusion(0.05),
        AdvectionDivergenceFormVector(
            TwoThirdsRule, variable="velocity", velocity="velocity"
        ),
        forcing,
    ]
    return Equation("velocity", terms, projection=Project)


def initial_velocity_spectral(mesh: Mesh) -> torch.Tensor:
    velocity_physical = flows.taylor_green_2d_physical(mesh, 0.05, 0)
    return mesh.decomposition.to_spectral(velocity_physical)


def test_the_offline_pass_equals_the_online_pass_at_the_output_times(
    tmp_path: Path,
) -> None:
    mesh = make_mesh(8, 2, LENGTH)
    forcing = make_forcing(mesh)
    equation = forced_equation(mesh, forcing)
    integrator = IFRK4(0.05)
    simulation = Simulation(mesh, [equation], integrator)
    state = simulation.state
    velocity = state["velocity"]
    forcing_spectral = equation.contribution(forcing, state, state["time"])
    requests: dict[str, Diagnostic] = {
        "kinetic_energy": KineticEnergy(velocity),
        "forcing_budget_spectrum": BudgetSpectrum(velocity, forcing_spectral),
    }
    outputs = Outputs(
        tmp_path, RunInfo({}), [Diagnostics(requests, 0.05), Restart(0.1)]
    )
    simulation.run({"velocity": initial_velocity_spectral(mesh)}, 0.3, outputs)
    gather(tmp_path, "time_series.h5", requests)
    online = read_time_series(tmp_path)
    plan = Plan(requests, mesh, name="offline")
    processes = offline_processes(plan)

    steps: list[int] = []
    for snapshot in snapshots(tmp_path, mesh):
        snapshot.resume_processes(processes)
        offline = plan.evaluate(snapshot.values(State(mesh, snapshot.state)))
        row = online["step"].tolist().index(snapshot.step)
        steps.append(snapshot.step)
        for name, value in offline.items():
            assert value.abs().max().item() > 0
            torch.testing.assert_close(
                value, online[name][row], rtol=TOLERANCE, atol=ROUND_OFF
            )
            snapshot.write(f"offline_{name}", value)
        with pytest.raises(ValueError, match="kinetic_energy"):
            snapshot.write("kinetic_energy", offline["kinetic_energy"])

    gather(tmp_path, "offline.h5", [f"offline_{name}" for name in requests])
    gathered = read_time_series(tmp_path, "offline.h5")
    assert steps == [0, 2, 4, 6] == gathered["step"].tolist()
    for name in requests:
        torch.testing.assert_close(
            gathered[f"offline_{name}"],
            online[name][::2],
            rtol=TOLERANCE,
            atol=ROUND_OFF,
        )
