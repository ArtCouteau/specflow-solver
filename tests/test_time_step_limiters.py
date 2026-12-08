import math
from pathlib import Path

import h5py
import torch

from specflow.equation import Equation
from specflow.graph.state import State
from specflow.integrators import IFRK4, LANDING_TOLERANCE, CFLLimiter, Integrator
from specflow.mesh import Mesh
from specflow.numerics.dealiasing import TwoThirdsProduct
from specflow.numerics.spectral import Project
from specflow.outputs import Outputs, TimeSeries
from specflow.physics import flows
from specflow.physics.energetics import Enstrophy, KineticEnergy
from specflow.physics.kinematics import CFLNumber
from specflow.simulation import Simulation
from specflow.snapshots import Snapshot, load_snapshot
from specflow.terms import AdvectionDivergenceFormVector, Diffusion

POINTS = 16
LENGTH = 1.0
VISCOSITY = 0.025
MEAN_FLOW = (0.5, 0.25)
TARGET = 0.45
INITIAL = 1e-3
INTERVAL = 0.25
INTERVALS = {"energies": 0.1, "enstrophies": 0.15}


def make_mesh() -> Mesh:
    return Mesh(POINTS, LENGTH, 2)


def make_integrator() -> Integrator:
    return IFRK4(INITIAL, [CFLLimiter("velocity", TARGET)])


def make_simulation(
    mesh: Mesh, outputs: Outputs | None, integrator: Integrator | None = None
) -> Simulation:
    terms = [
        Diffusion(mesh, VISCOSITY),
        AdvectionDivergenceFormVector(
            TwoThirdsProduct, variable="velocity", velocity="velocity"
        ),
    ]
    equation = Equation("velocity", terms, projection=Project)
    integrator = make_integrator() if integrator is None else integrator
    return Simulation(mesh, [equation], integrator, outputs)


def taylor_green_with_mean_flow(mesh: Mesh) -> State:
    velocity_physical = flows.taylor_green_2d_physical(mesh, VISCOSITY, 0.0)
    mean = torch.tensor(MEAN_FLOW, dtype=mesh.dtype).reshape(2, 1, 1)
    velocity_spectral = mesh.decomposition.to_spectral(velocity_physical + mean)
    return State(mesh, {"velocity": velocity_spectral})


def cfl_number(mesh: Mesh, snapshot: Snapshot) -> float:
    velocity_physical = mesh.decomposition.to_physical(snapshot.state["velocity"])
    speed = velocity_physical.abs().sum(dim=0).max().item()
    return snapshot.time_step * speed / mesh.spacing


def snapshots(mesh: Mesh, directory: Path) -> list[Snapshot]:
    return [load_snapshot(p, mesh) for p in sorted(directory.glob("snapshot_*.h5"))]


def test_the_cfl_number_reaches_its_target(tmp_path: Path) -> None:
    mesh = make_mesh()
    integrator = make_integrator()

    make_simulation(mesh, Outputs(tmp_path, INTERVAL), integrator).run(
        taylor_green_with_mean_flow(mesh), 1
    )

    written = snapshots(mesh, tmp_path)
    assert written[0].time_step == INITIAL
    for snapshot in written[1:]:
        assert math.isclose(cfl_number(mesh, snapshot), TARGET, rel_tol=1e-12)
    assert math.isclose(integrator.limits["cfl"].value, TARGET, rel_tol=1e-12)


def test_a_time_series_records_the_cfl_number_at_the_proposed_time_step(
    tmp_path: Path,
) -> None:
    mesh = make_mesh()
    integrator = make_integrator()
    state = taylor_green_with_mean_flow(mesh)
    cfl = CFLNumber(state["velocity"], integrator.proposed_time_step)
    outputs = Outputs(tmp_path, INTERVAL, {"cfl": TimeSeries({"cfl": cfl}, INTERVAL)})

    make_simulation(mesh, outputs, integrator).run(state, 1)

    recorded = read_dataset(tmp_path / "cfl.h5", "cfl")
    expected = [cfl_number(mesh, snapshot) for snapshot in snapshots(mesh, tmp_path)]
    torch.testing.assert_close(
        recorded, torch.tensor(expected, dtype=torch.float64), rtol=1e-12, atol=0
    )


def read_dataset(path: Path, name: str) -> torch.Tensor:
    with h5py.File(path, "r") as series:
        dataset = series[name]
        assert isinstance(dataset, h5py.Dataset)
        return torch.as_tensor(dataset[()])


def test_each_time_series_lands_on_the_multiples_of_its_interval(
    tmp_path: Path,
) -> None:
    mesh = make_mesh()
    state = taylor_green_with_mean_flow(mesh)
    velocity = state["velocity"]
    time_series = {
        "energies": TimeSeries(
            {"kinetic_energy": KineticEnergy(velocity)}, INTERVALS["energies"]
        ),
        "enstrophies": TimeSeries(
            {"enstrophy": Enstrophy(velocity)}, INTERVALS["enstrophies"]
        ),
    }
    outputs = Outputs(tmp_path, INTERVAL, time_series)

    make_simulation(mesh, outputs).run(state, 1)

    rows = {"energies": 11, "enstrophies": 7}
    for name, interval in INTERVALS.items():
        times = read_dataset(tmp_path / f"{name}.h5", "time")
        expected = torch.arange(len(times), dtype=torch.float64) * interval
        assert len(times) == rows[name]
        torch.testing.assert_close(
            times, expected, rtol=0, atol=LANDING_TOLERANCE * interval
        )
