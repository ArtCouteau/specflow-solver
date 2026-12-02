import logging
import math
from collections.abc import Mapping
from pathlib import Path

import h5py
import pytest
import torch

from specflow import flows
from specflow.catalogue import (
    Average,
    Constant,
    Contribution,
    Diagnostic,
    DissipationPhysical,
    DivergencePhysical,
    EnstrophyPhysical,
    Field,
    FluctuationKineticEnergyPhysical,
    InjectionRatePhysical,
    KineticEnergyPhysical,
    LongitudinalDerivativesPhysical,
    Physical,
    PseudoDissipationPhysical,
    TransverseDerivativesPhysical,
    Variable,
    VorticityPhysical,
)
from specflow.decomposition import SerialDecomposition
from specflow.equation import Equation
from specflow.integrators import IFRK4, FixedTimeStep
from specflow.mesh import Mesh
from specflow.outputs import Outputs
from specflow.processing import diagnostics
from specflow.processing.spectra import Shells
from specflow.simulation import Simulation
from specflow.terms import Diffusion, OrnsteinUhlenbeckForcing, Term

POINTS = 8
LENGTH = 2 * math.pi
VISCOSITY = 0.01
TIME_STEP = 0.01
INTERVAL = 0.1

VELOCITY = Variable("velocity")
NU = Constant(VISCOSITY)


def make_mesh(dimension: int) -> Mesh:
    return Mesh(POINTS, LENGTH, dimension, SerialDecomposition(POINTS, dimension))


def taylor_green_spectral(mesh: Mesh) -> torch.Tensor:
    return mesh.decomposition.to_spectral(flows.taylor_green_3d_physical(mesh))


def random_spectral(mesh: Mesh) -> torch.Tensor:
    shells = Shells(mesh)
    spectrum = torch.zeros(len(shells.wavenumbers), dtype=mesh.dtype)
    spectrum[1:3] = 1.0
    generator = torch.Generator().manual_seed(0)
    return flows.random_velocity_spectral(mesh, spectrum, generator)


def make_forcing(mesh: Mesh) -> OrnsteinUhlenbeckForcing:
    return OrnsteinUhlenbeckForcing(mesh, 0.5, 0.3, 2.0, seed=3)


def run_at_time_0(
    path: Path,
    mesh: Mesh,
    velocity_spectral: torch.Tensor,
    expressions: Mapping[str, Diagnostic],
    forcing: Term | None = None,
    projected: bool = True,
) -> dict[str, torch.Tensor]:
    terms: list[Term] = [
        Diffusion(mesh, "velocity", VISCOSITY, components=(mesh.dimension,))
    ]
    if forcing is not None:
        terms.append(forcing)
    projection = mesh.project if projected else None
    equation = Equation("momentum", "velocity", terms, projection=projection)
    outputs = Outputs(path, INTERVAL, expressions=[expressions])
    simulation = Simulation(mesh, [equation], IFRK4(FixedTimeStep(TIME_STEP)), outputs)
    simulation.run({"velocity": velocity_spectral}, 0.0)
    (snapshot_path,) = sorted(path.glob("snapshot_*.h5"))
    with h5py.File(snapshot_path, "r") as snapshot:
        group = snapshot["diagnostics"]
        assert isinstance(group, h5py.Group)
        written: dict[str, torch.Tensor] = {}
        for name in group:
            dataset = group[name]
            assert isinstance(dataset, h5py.Dataset)
            written[str(name)] = torch.as_tensor(dataset[()])
        return written


def test_the_averages_of_a_taylor_green_velocity_match_their_analytic_values(
    tmp_path: Path,
) -> None:
    mesh = make_mesh(3)

    written = run_at_time_0(
        tmp_path,
        mesh,
        taylor_green_spectral(mesh),
        {
            "average_dissipation": Average(DissipationPhysical(VELOCITY, NU)),
            "average_pseudo_dissipation": Average(
                PseudoDissipationPhysical(VELOCITY, NU)
            ),
            "average_enstrophy": Average(EnstrophyPhysical(VELOCITY)),
            "average_fluctuation_kinetic_energy": Average(
                FluctuationKineticEnergyPhysical(VELOCITY)
            ),
        },
    )

    assert written["average_dissipation"].item() == pytest.approx(
        0.75 * VISCOSITY, rel=1e-13
    )
    assert written["average_pseudo_dissipation"].item() == pytest.approx(
        0.75 * VISCOSITY, rel=1e-13
    )
    assert written["average_enstrophy"].item() == pytest.approx(0.375, rel=1e-13)
    assert written["average_fluctuation_kinetic_energy"].item() == pytest.approx(
        0.125, rel=1e-13
    )


def test_the_viscosity_is_an_attribute_of_the_average_dissipation(
    tmp_path: Path,
) -> None:
    mesh = make_mesh(3)

    run_at_time_0(
        tmp_path,
        mesh,
        taylor_green_spectral(mesh),
        {"average_dissipation": Average(DissipationPhysical(VELOCITY, NU))},
    )

    (snapshot_path,) = sorted(tmp_path.glob("snapshot_*.h5"))
    with h5py.File(snapshot_path, "r") as snapshot:
        dataset = snapshot["diagnostics/average_dissipation"]
        assert isinstance(dataset, h5py.Dataset)
        assert dict(dataset.attrs) == {"viscosity": VISCOSITY}


def test_the_average_injection_rate_matches_the_processing_function(
    tmp_path: Path,
) -> None:
    mesh = make_mesh(3)
    forcing = make_forcing(mesh)
    velocity_spectral = random_spectral(mesh)

    written = run_at_time_0(
        tmp_path,
        mesh,
        velocity_spectral,
        {
            "average_injection_rate": Average(
                InjectionRatePhysical(VELOCITY, Contribution(forcing))
            )
        },
        forcing,
    )

    expected = diagnostics.injection_rate(
        mesh, velocity_spectral, forcing.contribution({}, 0.0)
    )
    assert expected.abs().item() > 1e-6
    assert written["average_injection_rate"].item() == pytest.approx(
        expected.item(), rel=1e-12
    )


@pytest.mark.parametrize("dimension", [2, 3])
def test_the_averages_of_fields_at_the_mesh_points_match_their_parseval_sums(
    tmp_path: Path, dimension: int
) -> None:
    mesh = make_mesh(dimension)
    forcing = make_forcing(mesh)
    velocity_spectral = random_spectral(mesh)
    mean_spectral = velocity_spectral.clone()
    mean_spectral[(..., *dimension * (0,))] += 0.3
    fields: dict[str, Field[Physical]] = {
        "dissipation": DissipationPhysical(VELOCITY, NU),
        "pseudo_dissipation": PseudoDissipationPhysical(VELOCITY, NU),
        "enstrophy": EnstrophyPhysical(VELOCITY),
        "fluctuation_kinetic_energy": FluctuationKineticEnergyPhysical(VELOCITY),
        "injection_rate": InjectionRatePhysical(VELOCITY, Contribution(forcing)),
    }
    averages = {f"average_{name}": Average(field) for name, field in fields.items()}

    written = run_at_time_0(
        tmp_path, mesh, mean_spectral, {**fields, **averages}, forcing
    )

    for name in fields:
        mean = written[name].mean().item()
        assert written[f"average_{name}"].item() == pytest.approx(mean, rel=1e-12)


def test_the_average_dissipation_of_an_unprojected_velocity_is_not_pseudo(
    tmp_path: Path,
) -> None:
    mesh = make_mesh(1)
    amplitude = 0.7
    x = mesh.coordinates[0]
    velocity_physical = (amplitude * torch.sin(x)).unsqueeze(0)
    velocity_spectral = mesh.decomposition.to_spectral(velocity_physical)
    dissipation = DissipationPhysical(VELOCITY, NU)

    written = run_at_time_0(
        tmp_path,
        mesh,
        velocity_spectral,
        {"dissipation": dissipation, "average_dissipation": Average(dissipation)},
        projected=False,
    )

    exact = VISCOSITY * amplitude**2
    assert written["dissipation"].mean().item() == pytest.approx(exact, rel=1e-12)
    assert written["average_dissipation"].item() == pytest.approx(exact, rel=1e-12)


def test_the_averages_of_the_energy_budget_cost_no_transform(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    mesh = make_mesh(3)
    forcing = make_forcing(mesh)
    fields: list[Field[Physical]] = [
        DissipationPhysical(VELOCITY, NU),
        PseudoDissipationPhysical(VELOCITY, NU),
        EnstrophyPhysical(VELOCITY),
        FluctuationKineticEnergyPhysical(VELOCITY),
        InjectionRatePhysical(VELOCITY, Contribution(forcing)),
    ]

    with caplog.at_level(logging.INFO, logger="specflow"):
        run_at_time_0(
            tmp_path,
            mesh,
            random_spectral(mesh),
            {
                f"average_{number}": Average(field)
                for number, field in enumerate(fields)
            },
            forcing,
        )

    (plan,) = [r.getMessage() for r in caplog.records if "plan" in r.getMessage()]
    for line in plan.splitlines()[1:]:
        assert "Physical" not in line.split(", replacing")[0]


def test_the_fluctuation_kinetic_energy_ignores_a_uniform_mean(tmp_path: Path) -> None:
    mesh = make_mesh(3)
    velocity_spectral = taylor_green_spectral(mesh)
    velocity_spectral[(..., 0, 0, 0)] += 0.3

    written = run_at_time_0(
        tmp_path,
        mesh,
        velocity_spectral,
        {
            "fluctuation": FluctuationKineticEnergyPhysical(VELOCITY),
            "energy": KineticEnergyPhysical(VELOCITY),
        },
    )

    fluctuation = written["fluctuation"].mean().item()
    assert fluctuation == pytest.approx(0.125, rel=1e-13)
    assert written["energy"].mean().item() > fluctuation


@pytest.mark.parametrize("dimension", [2, 3])
def test_the_vorticity_and_enstrophy_match_the_processing_functions(
    tmp_path: Path, dimension: int
) -> None:
    mesh = make_mesh(dimension)
    velocity_spectral = random_spectral(mesh)

    written = run_at_time_0(
        tmp_path,
        mesh,
        velocity_spectral,
        {
            "vorticity": VorticityPhysical(VELOCITY),
            "enstrophy": EnstrophyPhysical(VELOCITY),
        },
    )

    curl = mesh.curl_2d if dimension == 2 else mesh.curl_3d
    expected = mesh.decomposition.to_physical(curl(velocity_spectral))
    torch.testing.assert_close(written["vorticity"], expected, rtol=1e-12, atol=1e-14)
    torch.testing.assert_close(
        written["enstrophy"],
        diagnostics.local_enstrophy(mesh, velocity_spectral),
        rtol=1e-12,
        atol=1e-14,
    )


@pytest.mark.parametrize("dimension", [2, 3])
def test_the_derivatives_and_dissipation_match_the_processing_functions(
    tmp_path: Path, dimension: int
) -> None:
    mesh = make_mesh(dimension)
    velocity_spectral = random_spectral(mesh)

    written = run_at_time_0(
        tmp_path,
        mesh,
        velocity_spectral,
        {
            "longitudinal": LongitudinalDerivativesPhysical(VELOCITY),
            "transverse": TransverseDerivativesPhysical(VELOCITY),
            "dissipation": DissipationPhysical(VELOCITY, NU),
        },
    )

    expected = {
        "longitudinal": diagnostics.longitudinal_derivatives(mesh, velocity_spectral),
        "transverse": diagnostics.transverse_derivatives(mesh, velocity_spectral),
        "dissipation": diagnostics.local_dissipation(
            mesh, velocity_spectral, VISCOSITY
        ),
    }
    for name, value in expected.items():
        torch.testing.assert_close(written[name], value, rtol=1e-12, atol=1e-14)


def test_the_divergence_of_a_gradient_is_known(tmp_path: Path) -> None:
    mesh = make_mesh(2)
    x = mesh.coordinates[0]
    velocity_physical = torch.stack([-torch.sin(x), torch.zeros_like(x)])
    velocity_spectral = mesh.decomposition.to_spectral(velocity_physical)

    written = run_at_time_0(
        tmp_path, mesh, velocity_spectral, {"divergence": DivergencePhysical(VELOCITY)}
    )

    torch.testing.assert_close(
        written["divergence"], -torch.cos(x), rtol=1e-12, atol=1e-14
    )
