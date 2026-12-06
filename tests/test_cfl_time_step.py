import math
from pathlib import Path

import h5py
import torch

from specflow.equation import Equation
from specflow.graph.expressions import Input
from specflow.integrators import IFRK4, LANDING_TOLERANCE, CFLTimeStep
from specflow.mesh import Mesh
from specflow.numerics.dealiasing import TwoThirdsDealiasing
from specflow.numerics.decomposition import SerialDecomposition
from specflow.numerics.operations import Project
from specflow.outputs import Outputs, Snapshot, TimeSeries, load_snapshot
from specflow.physics import flows
from specflow.physics.energetics import Enstrophy, KineticEnergy
from specflow.simulation import Simulation
from specflow.terms import AdvectionDivergenceForm, Diffusion

POINTS = 16
LENGTH = 1.0
VISCOSITY = 0.025
MEAN_FLOW = (0.5, 0.25)
TARGET = 0.45
INITIAL = 1e-3
INTERVAL = 0.25
INTERVALS = {"energies": 0.1, "enstrophies": 0.15}


def make_mesh() -> Mesh:
    return Mesh(POINTS, LENGTH, 2, SerialDecomposition(POINTS, 2))


def make_simulation(
    mesh: Mesh, outputs: Outputs | None, initial: float = INITIAL
) -> Simulation:
    terms = [
        Diffusion(mesh, "velocity", VISCOSITY, components=(2,)),
        AdvectionDivergenceForm(mesh, TwoThirdsDealiasing(mesh), "velocity"),
    ]
    equation = Equation("momentum", "velocity", terms, projection=Project)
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

    make_simulation(mesh, Outputs(tmp_path, INTERVAL)).run(
        taylor_green_with_mean_flow(mesh), 1
    )

    written = snapshots(mesh, tmp_path)
    assert written[0].time_step == INITIAL
    for snapshot in written[1:]:
        assert math.isclose(cfl_number(mesh, snapshot), TARGET, rel_tol=1e-12)


def read_times(path: Path) -> torch.Tensor:
    with h5py.File(path, "r") as series:
        dataset = series["time"]
        assert isinstance(dataset, h5py.Dataset)
        return torch.as_tensor(dataset[()])


def test_each_time_series_lands_on_the_multiples_of_its_interval(
    tmp_path: Path,
) -> None:
    mesh = make_mesh()
    velocity = Input("velocity")
    time_series = {
        "energies": TimeSeries(
            {"kinetic_energy": KineticEnergy(velocity)}, INTERVALS["energies"]
        ),
        "enstrophies": TimeSeries(
            {"enstrophy": Enstrophy(velocity)}, INTERVALS["enstrophies"]
        ),
    }
    outputs = Outputs(tmp_path, INTERVAL, time_series)

    make_simulation(mesh, outputs).run(taylor_green_with_mean_flow(mesh), 1)

    rows = {"energies": 11, "enstrophies": 7}
    for name, interval in INTERVALS.items():
        times = read_times(tmp_path / f"{name}.h5")
        expected = torch.arange(len(times), dtype=torch.float64) * interval
        assert len(times) == rows[name]
        torch.testing.assert_close(
            times, expected, rtol=0, atol=LANDING_TOLERANCE * interval
        )
