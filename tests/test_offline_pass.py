import math
from pathlib import Path

import h5py
import torch

from specflow.equation import Equation
from specflow.graph.expressions import Expression, Input
from specflow.graph.plan import Plan
from specflow.integrators import IFRK4, FixedTimeStep
from specflow.mesh import Mesh
from specflow.numerics.dealiasing import TwoThirdsDealiasing
from specflow.numerics.spectral import Project
from specflow.numerics.shells import Shells
from specflow.outputs import Outputs, TimeSeries
from specflow.physics import flows
from specflow.physics.energetics import KineticEnergy
from specflow.physics.spectra import BudgetSpectrum
from specflow.simulation import Simulation
from specflow.snapshots import snapshots
from specflow.terms import (
    AdvectionDivergenceFormVector,
    Diffusion,
    ForcingOrnsteinUhlenbeck,
)

LENGTH = 2 * math.pi


def read_time_series(directory: Path) -> dict[str, torch.Tensor]:
    with h5py.File(directory / "time_series.h5", "r") as series:
        values: dict[str, torch.Tensor] = {}
        for name in map(str, series):
            dataset = series[name]
            assert isinstance(dataset, h5py.Dataset)
            if name != "commit":
                values[name] = torch.as_tensor(dataset[()])
        return values


def make_forcing(mesh: Mesh) -> ForcingOrnsteinUhlenbeck:
    return ForcingOrnsteinUhlenbeck(mesh, 0.5, 0.7, 2.0, 3, name="forcing")


def forced_equation(mesh: Mesh, forcing: ForcingOrnsteinUhlenbeck) -> Equation:
    terms = [
        Diffusion(mesh, 0.05),
        AdvectionDivergenceFormVector(
            TwoThirdsDealiasing(mesh), variable="velocity", velocity="velocity"
        ),
        forcing,
    ]
    return Equation("velocity", terms, projection=Project)


def forced_run(
    mesh: Mesh,
    equation: Equation,
    forcing: ForcingOrnsteinUhlenbeck,
    outputs: Outputs | None,
    end: float = 0.3,
) -> dict[str, torch.Tensor]:
    simulation = Simulation(
        mesh,
        [equation],
        IFRK4(FixedTimeStep(0.05)),
        outputs,
        stochastic_processes=[forcing.stochastic_process],
    )
    velocity_physical = flows.taylor_green_2d_physical(mesh, 0.05, 0)
    initial = {"velocity": mesh.decomposition.to_spectral(velocity_physical)}
    return simulation.run(initial, end)


def test_the_offline_pass_equals_the_online_pass_at_the_output_times(
    tmp_path: Path,
) -> None:
    mesh = Mesh(8, LENGTH, 2)
    forcing = make_forcing(mesh)
    equation = forced_equation(mesh, forcing)
    velocity = Input("velocity")
    forcing_spectral = equation.contribution(
        forcing, {"velocity": velocity}, Input("time")
    )
    requests: dict[str, Expression] = {
        "kinetic_energy": KineticEnergy(velocity),
        "forcing_budget_spectrum": BudgetSpectrum(velocity, forcing_spectral, Shells()),
        "proposed_time_step": Input("time_step"),
    }
    time_series = {"time_series": TimeSeries(requests, 0.05)}
    forced_run(mesh, equation, forcing, Outputs(tmp_path, 0.1, time_series))
    online = read_time_series(tmp_path)
    plan = Plan(requests, mesh, name="offline")

    steps: list[int] = []
    for snapshot in snapshots(tmp_path, mesh):
        forcing.stochastic_process.resume(snapshot.stochastic_processes["forcing"])
        offline = plan.evaluate(**snapshot.inputs)
        row = online["step"].tolist().index(snapshot.step)
        steps.append(snapshot.step)
        for name, value in offline.items():
            assert value.abs().max().item() > 0
            torch.testing.assert_close(value, online[name][row], rtol=1e-12, atol=1e-15)

    assert steps == [0, 2, 4, 6]
