"""The 3D Taylor-Green vortex at Re 1600, compared with the Incompact3d reference.

The reference is the $512^3$ DNS of Dairay, Lamballais, Laizet and Vassilicos,
J. Comput. Phys. 337 (2017) 252-274, in ``data/TGV_Re1600.dat``. The run writes
snapshots only, to its output directory, ``taylor_green_3d_<N>`` by default; the
offline pass then writes into each snapshot that holds no diagnostics yet, those a
resumed run added, the kinetic energy, dissipation and enstrophy, the energy spectrum,
the budget spectra of advection and diffusion, the raw moments and histogram counts of
the longitudinal derivatives, and the shell wavenumbers and counts, and the time
series, rebuilt from the snapshots after removing any earlier one, stacks the kinetic
energy, dissipation and enstrophy. The case logs the peak dissipation of the time
series against the reference's; the time series has one row per snapshot, so its peak
is only as fine as the snapshot interval. The flow decays, so the window statistic of
the spectra, moments and counts only shows the wiring.

Usage: ``python cases/taylor_green_3d.py N [--output DIRECTORY] [--resume]``.
"""

import argparse
import logging
import math
from pathlib import Path

import h5py
import torch

from specflow import flows
from specflow.dealiasing import TwoThirdsDealiasing
from specflow.decomposition import SerialDecomposition
from specflow.equation import Equation
from specflow.integrators import IFRK4, CFLTimeStep
from specflow.mesh import Mesh
from specflow.outputs import TIME_SERIES_NAME, Outputs, snapshot_paths, snapshots
from specflow.processing import diagnostics, distributions, spectra
from specflow.processing.spectra import Shells
from specflow.processing.time_series import time_series
from specflow.simulation import Simulation
from specflow.terms import Diffusion, DivergenceAdvection

REFERENCE = Path(__file__).resolve().parents[1] / "data" / "TGV_Re1600.dat"
LENGTH = 2 * math.pi
VISCOSITY = 1 / 1600
CFL_TARGET = 0.5
INITIAL_TIME_STEP = 1e-3
SNAPSHOT_INTERVAL = 5.0
END = 20.0
DERIVATIVE_BOUND = 20.0
DERIVATIVE_BINS = 200
TIME_SERIES = ("energy", "dissipation", "enstrophy")

logger = logging.getLogger(__name__)


def reference_peak() -> tuple[float, float]:
    """Return the time and value of the reference's peak dissipation."""
    rows = [
        [float(value) for value in line.split()]
        for line in REFERENCE.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.startswith("#")
    ]
    columns = torch.tensor(rows, dtype=torch.float64).T
    return peak(columns[0], columns[3])


def peak(time: torch.Tensor, values: torch.Tensor) -> tuple[float, float]:
    """Return the time and value of the largest of a series of values."""
    index = int(values.argmax().item())
    return time[index].item(), values[index].item()


def series_peak(path: Path, name: str) -> tuple[float, float]:
    """Return the time and value of the peak of a diagnostic of a time series."""
    with h5py.File(path / TIME_SERIES_NAME, "r") as series:
        time, values = (read_column(series, key) for key in ("time", name))
    return peak(time, values)


def read_column(series: h5py.File, name: str) -> torch.Tensor:
    """Return one dataset of a time series."""
    dataset = series[name]
    if not isinstance(dataset, h5py.Dataset):
        raise ValueError(f"time series entry {name!r} is not a dataset")
    return torch.from_numpy(dataset[()])


def unprocessed_indices(directory: Path) -> list[int]:
    """Return the indices of the snapshots of a run that hold no diagnostics yet."""
    indices: list[int] = []
    for index, path in enumerate(snapshot_paths(directory)):
        with h5py.File(path, "r") as snapshot:
            if "diagnostics" not in snapshot:
                indices.append(index)
    return indices


def write_diagnostics(
    directory: Path, mesh: Mesh, equation: Equation, indices: list[int]
) -> None:
    """Write the diagnostics of the case into chosen snapshots of a directory."""
    shells = Shells(mesh)
    edges = torch.linspace(
        -DERIVATIVE_BOUND,
        DERIVATIVE_BOUND,
        DERIVATIVE_BINS + 1,
        dtype=mesh.dtype,
        device=mesh.device,
    )
    for snapshot in snapshots(directory, mesh, indices):
        velocity_spectral = snapshot.state["velocity"]
        snapshot.write("energy", diagnostics.kinetic_energy(mesh, velocity_spectral))
        snapshot.write(
            "dissipation",
            diagnostics.dissipation_rate(mesh, velocity_spectral, VISCOSITY),
        )
        snapshot.write("enstrophy", diagnostics.enstrophy(mesh, velocity_spectral))
        snapshot.write(
            "energy_spectrum", spectra.energy_spectrum(shells, velocity_spectral)
        )
        contributions = equation.contributions(snapshot.state, snapshot.time)
        for term in ("advection", "diffusion"):
            budget = spectra.budget_spectrum(
                shells, velocity_spectral, contributions[term]
            )
            snapshot.write(f"{term}_budget_spectrum", budget)
        derivatives_physical = diagnostics.longitudinal_derivatives_physical(
            mesh, velocity_spectral
        )
        snapshot.write(
            "longitudinal_derivative_moments",
            distributions.raw_moments(mesh, derivatives_physical),
        )
        snapshot.write(
            "longitudinal_derivative_counts",
            distributions.histogram(mesh, derivatives_physical, edges),
        )
        snapshot.write("shell_wavenumbers", shells.wavenumbers)
        snapshot.write("shell_counts", shells.counts)


def main() -> None:
    """Run the case, or resume it, then process its snapshots and log its peak."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("points", type=int, help="the number of points N")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--resume", action="store_true")
    arguments = parser.parse_args()
    points: int = arguments.points
    output: Path = arguments.output or Path(f"taylor_green_3d_{points}")
    logging.basicConfig(level=logging.INFO, format="%(name)s: %(message)s")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mesh = Mesh(points, LENGTH, 3, SerialDecomposition(points, 3), device=device)
    terms = [
        Diffusion(mesh, "velocity", VISCOSITY, components=(3,)),
        DivergenceAdvection(mesh, TwoThirdsDealiasing(mesh), "velocity"),
    ]
    equation = Equation("momentum", "velocity", terms, projection=mesh.project)

    outputs = Outputs(output, SNAPSHOT_INTERVAL)
    controller = CFLTimeStep(mesh, "velocity", CFL_TARGET, INITIAL_TIME_STEP)
    simulation = Simulation(mesh, [equation], IFRK4(controller), outputs)
    if arguments.resume:
        simulation.resume(END)
    else:
        velocity_physical = flows.taylor_green_3d_physical(mesh)
        state = {"velocity": mesh.decomposition.to_spectral(velocity_physical)}
        simulation.run(state, END)
    write_diagnostics(output, mesh, equation, unprocessed_indices(output))
    (output / TIME_SERIES_NAME).unlink(missing_ok=True)
    time_series(output, TIME_SERIES)

    peak_time, peak_dissipation = series_peak(output, "dissipation")
    reference_time, reference_dissipation = reference_peak()
    logger.info(
        f"peak dissipation {peak_dissipation:.5g} at t = {peak_time:.4g}; "
        f"reference {reference_dissipation:.5g} at t = {reference_time:.4g}"
    )


if __name__ == "__main__":
    main()
