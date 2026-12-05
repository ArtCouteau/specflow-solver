"""The 3D Taylor-Green vortex at Re 1600, compared with the Incompact3d reference.

The reference is the $512^3$ DNS of Dairay, Lamballais, Laizet and Vassilicos,
J. Comput. Phys. 337 (2017) 252-274, in ``data/TGV_Re1600.dat``. The online pass
writes every 0.02, to the time series ``time_series.h5`` of the output directory,
``taylor_green_3d_<N>`` by default, the kinetic energy, dissipation rate and enstrophy,
the energy spectrum, the budget spectra of advection and diffusion, the raw moments and
histogram counts of the longitudinal derivatives, and the shell wavenumbers and counts,
and every 0.1, to the time series ``planes.h5``, the velocity, the vorticity, the local
dissipation and the local enstrophy in the plane $x_3 = 0$. The case logs the peak
dissipation of ``time_series.h5``, its largest row, against the reference's at the end.
The flow decays, so the window statistic of the spectra, moments and counts only shows
the wiring.

Usage: ``python cases/taylor_green_3d.py N [--output DIRECTORY] [--resume]``.
"""

import argparse
import logging
import math
from pathlib import Path

import h5py
import torch

from specflow.equation import Equation
from specflow.integrators import IFRK4, CFLTimeStep
from specflow.mesh import Mesh
from specflow.numerics.dealiasing import TwoThirdsDealiasing
from specflow.numerics.decomposition import SerialDecomposition
from specflow.numerics.distributions import histogram, raw_moments
from specflow.numerics.operators import plane, to_physical
from specflow.numerics.shells import Shells, shell_counts, shell_wavenumbers
from specflow.outputs import Outputs, TimeSeries
from specflow.physics import flows
from specflow.physics.energetics import (
    dissipation_physical,
    dissipation_rate,
    enstrophy,
    enstrophy_physical,
    kinetic_energy,
)
from specflow.physics.kinematics import (
    longitudinal_derivatives_physical,
    vorticity_spectral,
)
from specflow.physics.spectra import budget_spectrum, energy_spectrum
from specflow.processing.contributions import contribution_spectral
from specflow.processing.evaluation import Expression, Request, apply, variable
from specflow.simulation import Simulation
from specflow.terms import AdvectionDivergenceForm, Diffusion

REFERENCE = Path(__file__).resolve().parents[1] / "data" / "TGV_Re1600.dat"
LENGTH = 2 * math.pi
VISCOSITY = 1 / 1600
CFL_TARGET = 0.5
INITIAL_TIME_STEP = 1e-3
SNAPSHOT_INTERVAL = 5.0
REQUESTS_INTERVAL = 0.02
TIME_SERIES = "time_series"
PLANES = "planes"
PLANES_INTERVAL = 0.1
END = 20.0
DERIVATIVE_BOUND = 20.0
DERIVATIVE_BINS = 200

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
    with h5py.File(path / f"{TIME_SERIES}.h5", "r") as series:
        time, values = (read_column(series, key) for key in ("time", name))
    return peak(time, values)


def read_column(series: h5py.File, name: str) -> torch.Tensor:
    """Return one dataset of a time series."""
    dataset = series[name]
    if not isinstance(dataset, h5py.Dataset):
        raise ValueError(f"time series entry {name!r} is not a dataset")
    return torch.from_numpy(dataset[()])


def momentum(term: str) -> Expression:
    """Return the contribution of one term of the momentum equation."""
    return apply(contribution_spectral, equation="momentum", term=term)


def requests() -> dict[str, Request]:
    """Return the requests of the scalars time series, by dataset name."""
    counts = apply(
        histogram,
        longitudinal_derivatives_physical,
        bound=DERIVATIVE_BOUND,
        bins=DERIVATIVE_BINS,
    )
    return {
        "energy": kinetic_energy,
        "dissipation_rate": dissipation_rate,
        "enstrophy": enstrophy,
        "energy_spectrum": energy_spectrum,
        "advection_budget_spectrum": apply(budget_spectrum, momentum("advection")),
        "diffusion_budget_spectrum": apply(budget_spectrum, momentum("diffusion")),
        "longitudinal_derivative_moments": apply(
            raw_moments, longitudinal_derivatives_physical
        ),
        "longitudinal_derivative_counts": counts,
        "shell_wavenumbers": shell_wavenumbers,
        "shell_counts": shell_counts,
    }


def planes() -> dict[str, Request]:
    """Return the requests of the planes time series, by dataset name."""
    fields: dict[str, Request] = {
        "velocity": apply(to_physical, variable("velocity")),
        "vorticity": apply(to_physical, vorticity_spectral),
        "dissipation": dissipation_physical,
        "enstrophy": enstrophy_physical,
    }
    return {f"{name}_plane": apply(plane, field) for name, field in fields.items()}


def main() -> None:
    """Run the case, or resume it, and log its peak dissipation."""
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
        AdvectionDivergenceForm(mesh, TwoThirdsDealiasing(mesh), "velocity"),
    ]
    equation = Equation("momentum", "velocity", terms, projection=mesh.project)

    constants = {"mesh": mesh, "viscosity": VISCOSITY, "shells": Shells(mesh)}
    outputs = Outputs(
        output,
        SNAPSHOT_INTERVAL,
        {
            TIME_SERIES: TimeSeries(requests(), REQUESTS_INTERVAL),
            PLANES: TimeSeries(planes(), PLANES_INTERVAL),
        },
        constants,
    )
    controller = CFLTimeStep(mesh, "velocity", CFL_TARGET, INITIAL_TIME_STEP)
    simulation = Simulation(mesh, [equation], IFRK4(controller), outputs)
    if arguments.resume:
        simulation.resume(END)
    else:
        velocity_physical = flows.taylor_green_3d_physical(mesh)
        state = {"velocity": mesh.decomposition.to_spectral(velocity_physical)}
        simulation.run(state, END)

    peak_time, peak_dissipation = series_peak(output, "dissipation_rate")
    reference_time, reference_dissipation = reference_peak()
    logger.info(
        f"peak dissipation {peak_dissipation:.5g} at t = {peak_time:.4g}; "
        f"reference {reference_dissipation:.5g} at t = {reference_time:.4g}"
    )


if __name__ == "__main__":
    main()
