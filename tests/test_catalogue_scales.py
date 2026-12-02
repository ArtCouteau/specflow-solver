import math
from pathlib import Path

import h5py
import pytest
import torch

from specflow import flows
from specflow.catalogue import (
    Average,
    Constant,
    KineticEnergyPhysical,
    ScalarDissipationPhysical,
    ScalarVarianceSpectral,
    Spectrum,
    Variable,
    hit_scales,
)
from specflow.decomposition import SerialDecomposition
from specflow.equation import Equation
from specflow.integrators import IFRK4, FixedTimeStep
from specflow.mesh import Mesh
from specflow.outputs import Outputs
from specflow.processing import diagnostics, scales, spectra
from specflow.simulation import Simulation
from specflow.terms import Diffusion

LENGTH = 2 * math.pi
VISCOSITY = 0.05
INTERVAL = 0.25

VELOCITY = Variable("velocity")


def read(path: Path, name: str) -> torch.Tensor:
    with h5py.File(path, "r") as snapshot:
        dataset = snapshot[name]
        assert isinstance(dataset, h5py.Dataset)
        return torch.as_tensor(dataset[()])


def test_the_hit_scales_match_the_processing_scale_functions(tmp_path: Path) -> None:
    points = 16
    mesh = Mesh(points, LENGTH, 3, SerialDecomposition(points, 3))
    diffusion = Diffusion(mesh, "velocity", VISCOSITY, components=(3,))
    equation = Equation("momentum", "velocity", [diffusion], projection=mesh.project)
    bundle = hit_scales(VELOCITY, Constant(VISCOSITY))
    outputs = Outputs(tmp_path, INTERVAL, expressions=[bundle])
    simulation = Simulation(mesh, [equation], IFRK4(FixedTimeStep(0.01)), outputs)
    velocity_physical = flows.taylor_green_3d_physical(mesh)
    velocity_physical[0] += 0.3
    velocity_spectral = mesh.decomposition.to_spectral(velocity_physical)

    simulation.run({"velocity": velocity_spectral}, 0.0)

    energy = diagnostics.fluctuation_kinetic_energy(mesh, velocity_spectral)
    dissipation = diagnostics.dissipation(mesh, velocity_spectral, VISCOSITY)
    shells = spectra.Shells(mesh)
    spectrum = spectra.energy_spectrum(shells, velocity_spectral)
    expected = {
        "rms_velocity": scales.rms_velocity(energy),
        "taylor_microscale": scales.taylor_microscale(energy, dissipation, VISCOSITY),
        "taylor_reynolds_number": scales.taylor_reynolds_number(
            energy, dissipation, VISCOSITY
        ),
        "kolmogorov_length": scales.kolmogorov_length(dissipation, VISCOSITY),
        "kolmogorov_time": scales.kolmogorov_time(dissipation, VISCOSITY),
        "integral_length": scales.integral_length(spectrum, shells.wavenumbers),
        "large_eddy_time": scales.large_eddy_time(spectrum, shells.wavenumbers),
        "resolution": scales.resolution(mesh, dissipation, VISCOSITY),
    }
    (path,) = sorted(tmp_path.glob("snapshot_*.h5"))
    assert set(bundle) == set(expected)
    for name, value in expected.items():
        written = read(path, f"diagnostics/{name}")
        torch.testing.assert_close(written, value, rtol=1e-12, atol=0)


def test_the_bundle_with_another_mapping_holding_one_of_its_names_fails(
    tmp_path: Path,
) -> None:
    bundle = hit_scales(VELOCITY, Constant(VISCOSITY))
    other = {"resolution": Average(KineticEnergyPhysical(VELOCITY))}

    with pytest.raises(ValueError, match="resolution"):
        Outputs(tmp_path, INTERVAL, expressions=[bundle, other])


def test_each_scalar_gets_its_dissipation_and_spectrum_on_single_modes(
    tmp_path: Path,
) -> None:
    points = 16
    mesh = Mesh(points, LENGTH, 2, SerialDecomposition(points, 2))
    x, y = mesh.coordinates
    modes = {"theta": (0.7, 2, 0.1), "phi": (1.3, 3, 0.02)}
    equations = [
        Equation(f"{name}_transport", name, [Diffusion(mesh, name, diffusivity)])
        for name, (_, _, diffusivity) in modes.items()
    ]
    state = {
        "theta": mesh.decomposition.to_spectral(0.4 + 0.7 * torch.sin(2 * x)),
        "phi": mesh.decomposition.to_spectral(1.3 * torch.cos(3 * y)),
    }
    expressions = [
        {
            f"{name}_dissipation": Average(
                ScalarDissipationPhysical(Variable(name), Constant(diffusivity))
            ),
            f"{name}_spectrum": Spectrum(ScalarVarianceSpectral(Variable(name))),
        }
        for name, (_, _, diffusivity) in modes.items()
    ]
    outputs = Outputs(tmp_path, INTERVAL, expressions=expressions)
    simulation = Simulation(mesh, equations, IFRK4(FixedTimeStep(0.01)), outputs)

    simulation.run(state, 0.0)

    (path,) = sorted(tmp_path.glob("snapshot_*.h5"))
    width = 2 * math.pi / LENGTH
    for name, (amplitude, wavenumber, diffusivity) in modes.items():
        variance = 0.5 * amplitude**2
        dissipation = read(path, f"diagnostics/{name}_dissipation")
        expected = 2 * diffusivity * wavenumber**2 * variance
        assert dissipation.item() == pytest.approx(expected, rel=1e-12)
        spectrum = read(path, f"diagnostics/{name}_spectrum")
        expected_spectrum = torch.zeros_like(spectrum)
        expected_spectrum[wavenumber] = variance / width
        torch.testing.assert_close(spectrum, expected_spectrum, rtol=1e-12, atol=1e-15)
