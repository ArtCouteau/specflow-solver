import math
from pathlib import Path

import h5py
import torch

from specflow import flows
from specflow.catalogue import (
    Average,
    BudgetSpectral,
    Contribution,
    Diagnostic,
    Flux,
    KineticEnergyPhysical,
    KineticEnergySpectral,
    Spectrum,
    Variable,
)
from specflow.dealiasing import TwoThirdsDealiasing
from specflow.decomposition import SerialDecomposition
from specflow.equation import Equation
from specflow.integrators import IFRK4, FixedTimeStep
from specflow.mesh import Mesh
from specflow.outputs import Outputs
from specflow.processing.spectra import Shells, budget_spectrum, flux
from specflow.simulation import Simulation
from specflow.terms import Diffusion, DivergenceAdvection, OrnsteinUhlenbeckForcing

POINTS = 16
LENGTH = 2 * math.pi
VISCOSITY = 0.5
AMPLITUDE = 0.75
TIME_STEP = 0.05
INTERVAL = 0.25
END = 0.5
TOLERANCE = 1e-12

VELOCITY = Variable("velocity")


def read(path: Path, name: str) -> torch.Tensor:
    with h5py.File(path, "r") as snapshot:
        dataset = snapshot[name]
        assert isinstance(dataset, h5py.Dataset)
        return torch.as_tensor(dataset[()])


def time_of(path: Path) -> float:
    with h5py.File(path, "r") as snapshot:
        return float(torch.as_tensor(snapshot.attrs["time"]).item())


def snapshots(path: Path) -> list[Path]:
    return sorted(path.glob("snapshot_*.h5"))


def run_1d(path: Path, expressions: dict[str, Diagnostic]) -> Mesh:
    mesh = Mesh(POINTS, LENGTH, 1, SerialDecomposition(POINTS, 1))
    term = Diffusion(mesh, "velocity", VISCOSITY, components=(1,))
    equation = Equation("momentum", "velocity", [term])
    outputs = Outputs(path, INTERVAL, expressions=[expressions])
    simulation = Simulation(mesh, [equation], IFRK4(FixedTimeStep(TIME_STEP)), outputs)
    velocity_physical = flows.diffusion_1d_physical(mesh, {1: AMPLITUDE}, VISCOSITY, 0)
    velocity_spectral = mesh.decomposition.to_spectral(velocity_physical.unsqueeze(0))
    simulation.run({"velocity": velocity_spectral}, END)
    return mesh


def test_the_energy_spectrum_of_one_shell_matches_its_analytic_value(
    tmp_path: Path,
) -> None:
    run_1d(
        tmp_path,
        {
            "energy_spectrum": Spectrum(KineticEnergySpectral(VELOCITY)),
            "kinetic_energy": Average(KineticEnergyPhysical(VELOCITY)),
        },
    )

    width = 2 * math.pi / LENGTH
    paths = snapshots(tmp_path)
    assert len(paths) == 3
    for path in paths:
        time = time_of(path)
        spectrum = read(path, "diagnostics/energy_spectrum")
        energy = 0.25 * AMPLITUDE**2 * math.exp(-2 * VISCOSITY * time)
        expected = torch.zeros_like(spectrum)
        expected[1] = energy / width
        torch.testing.assert_close(spectrum, expected, rtol=TOLERANCE, atol=1e-15)
        average = read(path, "diagnostics/kinetic_energy")
        torch.testing.assert_close(
            spectrum.sum() * width, average, rtol=TOLERANCE, atol=0
        )


def test_a_snapshot_holds_the_shells_when_a_spectrum_is_requested(
    tmp_path: Path,
) -> None:
    mesh = run_1d(tmp_path, {"spectrum": Spectrum(KineticEnergySpectral(VELOCITY))})

    shells = Shells(mesh)
    for path in snapshots(tmp_path):
        torch.testing.assert_close(read(path, "shells/wavenumbers"), shells.wavenumbers)
        torch.testing.assert_close(read(path, "shells/counts"), shells.counts)


def test_a_snapshot_holds_no_shells_without_a_spectrum(tmp_path: Path) -> None:
    run_1d(tmp_path, {"kinetic_energy": Average(KineticEnergyPhysical(VELOCITY))})

    for path in snapshots(tmp_path):
        with h5py.File(path, "r") as snapshot:
            assert "shells" not in snapshot


def random_velocity_spectral(mesh: Mesh) -> torch.Tensor:
    generator = torch.Generator().manual_seed(0)
    shape = (mesh.dimension, *mesh.physical_shape)
    field_physical = torch.randn(shape, generator=generator, dtype=mesh.dtype)
    field_spectral = mesh.decomposition.to_spectral(field_physical)
    integers_squared = mesh.wavenumbers_squared * (mesh.length / (2 * math.pi)) ** 2
    field_spectral.mul_(integers_squared < (mesh.points / 3) ** 2)
    return mesh.project(field_spectral)


def test_the_budget_spectra_and_flux_match_the_processing_functions(
    tmp_path: Path,
) -> None:
    points = 8
    mesh = Mesh(points, LENGTH, 3, SerialDecomposition(points, 3))
    diffusion = Diffusion(mesh, "velocity", VISCOSITY, components=(3,))
    advection = DivergenceAdvection(mesh, TwoThirdsDealiasing(mesh), "velocity")
    forcing = OrnsteinUhlenbeckForcing(mesh, 0.5, 0.7, 2.0, 3)
    terms = (diffusion, advection, forcing)
    equation = Equation("momentum", "velocity", terms, projection=mesh.project)
    budgets: dict[str, Diagnostic] = {
        term.name: Spectrum(BudgetSpectral(VELOCITY, Contribution(term)))
        for term in terms
    }
    advection_flux = Flux(Spectrum(BudgetSpectral(VELOCITY, Contribution(advection))))
    outputs = Outputs(
        tmp_path, INTERVAL, expressions=[budgets, {"advection_flux": advection_flux}]
    )
    simulation = Simulation(mesh, [equation], IFRK4(FixedTimeStep(0.01)), outputs)
    velocity_spectral = random_velocity_spectral(mesh)

    simulation.run({"velocity": velocity_spectral}, 0.0)

    shells = Shells(mesh)
    (path,) = snapshots(tmp_path)
    contributions = equation.contributions({"velocity": velocity_spectral}, 0.0)
    for name, contribution_spectral in contributions.items():
        expected = budget_spectrum(shells, velocity_spectral, contribution_spectral)
        written = read(path, f"diagnostics/{name}")
        scale = float(expected.abs().max().item())
        torch.testing.assert_close(written, expected, rtol=0, atol=1e-14 * scale)
    expected_flux = flux(
        shells, budget_spectrum(shells, velocity_spectral, contributions["advection"])
    )
    written_flux = read(path, "diagnostics/advection_flux")
    scale = float(expected_flux.abs().max().item())
    torch.testing.assert_close(written_flux, expected_flux, rtol=0, atol=1e-14 * scale)
