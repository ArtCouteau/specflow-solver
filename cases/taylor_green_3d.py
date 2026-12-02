"""The 3D Taylor-Green vortex at Re 1600, compared with the Incompact3d reference.

The reference is the $512^3$ DNS of Dairay, Lamballais, Laizet and Vassilicos,
J. Comput. Phys. 337 (2017) 252-274, in ``data/TGV_Re1600.dat``. The run writes a
snapshot every 0.1 into its output directory, ``taylor_green_3d_<N>`` by default,
holding the average kinetic energy, dissipation and enstrophy, the energy spectrum,
the budget spectra of advection and diffusion, and the raw moments and histogram
counts of the longitudinal derivatives; the state is in the final snapshot only,
since 200 full states at $512^3$ would not fit. So only a finished run can be
resumed, to extend it to a later end time; a killed run left no state behind and
must restart in a fresh directory. At the end, the case builds the time series of
the averages, unless the directory holds one already, and logs its peak dissipation
against the reference's; the flow decays, so a window statistic would only show the
wiring.

Usage: ``python cases/taylor_green_3d.py N [--output DIRECTORY] [--end TIME]
[--resume]``.
"""

import argparse
import logging
import math
from pathlib import Path

import h5py
import torch

from specflow import flows
from specflow.catalogue import (
    Average,
    BudgetSpectral,
    Constant,
    Contribution,
    Diagnostic,
    DissipationPhysical,
    EnstrophyPhysical,
    Histogram,
    KineticEnergyPhysical,
    KineticEnergySpectral,
    LongitudinalDerivativesPhysical,
    Moments,
    Spectrum,
    Variable,
)
from specflow.dealiasing import TwoThirdsDealiasing
from specflow.decomposition import SerialDecomposition
from specflow.equation import Equation
from specflow.integrators import IFRK4, CFLTimeStep
from specflow.mesh import Mesh
from specflow.outputs import TIME_SERIES_NAME, Outputs
from specflow.processing.time_series import time_series
from specflow.simulation import Simulation
from specflow.terms import Diffusion, DivergenceAdvection, Term

REFERENCE = Path(__file__).resolve().parents[1] / "data" / "TGV_Re1600.dat"
LENGTH = 2 * math.pi
VISCOSITY = 1 / 1600
CFL_TARGET = 0.5
INITIAL_TIME_STEP = 1e-3
SNAPSHOT_INTERVAL = 0.1
END = 20.0
DERIVATIVE_BOUND = 20.0
DERIVATIVE_BINS = 200
SERIES = ("kinetic_energy", "dissipation", "enstrophy")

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


def requested_diagnostics(
    advection: Term, diffusion: Term, viscosity: float
) -> dict[str, Diagnostic]:
    """Return the diagnostics written into each snapshot, by name."""
    velocity = Variable("velocity")
    derivatives_physical = LongitudinalDerivativesPhysical(velocity)
    return {
        "kinetic_energy": Average(KineticEnergyPhysical(velocity)),
        "dissipation": Average(DissipationPhysical(velocity, Constant(viscosity))),
        "enstrophy": Average(EnstrophyPhysical(velocity)),
        "energy_spectrum": Spectrum(KineticEnergySpectral(velocity)),
        "advection_budget_spectrum": Spectrum(
            BudgetSpectral(velocity, Contribution(advection))
        ),
        "diffusion_budget_spectrum": Spectrum(
            BudgetSpectral(velocity, Contribution(diffusion))
        ),
        "longitudinal_derivative_moments": Moments(derivatives_physical),
        "longitudinal_derivative_counts": Histogram(
            derivatives_physical, -DERIVATIVE_BOUND, DERIVATIVE_BOUND, DERIVATIVE_BINS
        ),
    }


def main() -> None:
    """Run the case, or extend a finished run, and log its peak dissipation."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("points", type=int, help="the number of points N")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--end", type=float, default=END, help="the end time")
    parser.add_argument(
        "--resume",
        action="store_true",
        help=(
            "extend a finished run to a later end time; a killed run left no "
            "state behind and must restart in a fresh directory"
        ),
    )
    arguments = parser.parse_args()
    points: int = arguments.points
    end: float = arguments.end
    output: Path = arguments.output or Path(f"taylor_green_3d_{points}")
    logging.basicConfig(level=logging.INFO, format="%(name)s: %(message)s")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mesh = Mesh(points, LENGTH, 3, SerialDecomposition(points, 3), device=device)
    diffusion = Diffusion(mesh, "velocity", VISCOSITY, components=(3,))
    advection = DivergenceAdvection(mesh, TwoThirdsDealiasing(mesh), "velocity")
    equation = Equation(
        "momentum", "velocity", [diffusion, advection], projection=mesh.project
    )
    expressions = requested_diagnostics(advection, diffusion, VISCOSITY)
    outputs = Outputs(output, SNAPSHOT_INTERVAL, [expressions])
    controller = CFLTimeStep(mesh, "velocity", CFL_TARGET, INITIAL_TIME_STEP)
    simulation = Simulation(mesh, [equation], IFRK4(controller), outputs)
    if arguments.resume:
        simulation.resume(end)
    else:
        velocity_physical = flows.taylor_green_3d_physical(mesh)
        state = {"velocity": mesh.decomposition.to_spectral(velocity_physical)}
        simulation.run(state, end)

    if not (output / TIME_SERIES_NAME).exists():
        time_series(output, SERIES)
    peak_time, peak_dissipation = series_peak(output, "dissipation")
    reference_time, reference_dissipation = reference_peak()
    logger.info(
        f"peak dissipation {peak_dissipation:.5g} at t = {peak_time:.4g}; "
        f"reference {reference_dissipation:.5g} at t = {reference_time:.4g}"
    )


if __name__ == "__main__":
    main()
