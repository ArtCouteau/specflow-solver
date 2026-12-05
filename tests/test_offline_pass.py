import math
from pathlib import Path

import h5py
import torch

from specflow.equation import Equation
from specflow.integrators import IFRK4, FixedTimeStep
from specflow.mesh import Mesh
from specflow.numerics.dealiasing import TwoThirdsDealiasing
from specflow.numerics.decomposition import SerialDecomposition
from specflow.numerics.shells import Shells
from specflow.outputs import Outputs, TimeSeries, snapshots
from specflow.physics import flows
from specflow.physics.energetics import kinetic_energy
from specflow.physics.spectra import budget_spectrum
from specflow.processing.contributions import contribution_spectral
from specflow.processing.evaluation import Request, apply, evaluate
from specflow.simulation import Simulation
from specflow.terms import (
    AdvectionDivergenceForm,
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
    return ForcingOrnsteinUhlenbeck(mesh, 0.5, 0.7, 2.0, 3)


def forced_equation(mesh: Mesh, forcing: ForcingOrnsteinUhlenbeck) -> Equation:
    terms = [
        Diffusion(mesh, "velocity", 0.05, components=(mesh.dimension,)),
        AdvectionDivergenceForm(mesh, TwoThirdsDealiasing(mesh), "velocity"),
        forcing,
    ]
    return Equation("momentum", "velocity", terms, projection=mesh.project)


def forced_run(
    mesh: Mesh,
    forcing: ForcingOrnsteinUhlenbeck,
    outputs: Outputs | None,
    end: float = 0.3,
) -> dict[str, torch.Tensor]:
    equation = forced_equation(mesh, forcing)
    simulation = Simulation(mesh, [equation], IFRK4(FixedTimeStep(0.05)), outputs)
    velocity_physical = flows.taylor_green_2d_physical(mesh, 0.05, 0)
    initial = {"velocity": mesh.decomposition.to_spectral(velocity_physical)}
    return simulation.run(initial, end)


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
    time_series = {"time_series": TimeSeries(requests, 0.05)}
    outputs = Outputs(tmp_path, 0.1, time_series, constants)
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
