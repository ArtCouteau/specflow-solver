import math

import pytest
import torch

from specflow.equation import Equation
from specflow.graph.expressions import Capture, Expression
from specflow.graph.plan import Plan, evaluate
from specflow.graph.state import State
from specflow.mesh import Mesh
from specflow.numerics.dealiasing import TwoThirdsProduct
from specflow.numerics.reductions import VolumeAverage
from specflow.numerics.shells import ShellIntegral
from specflow.numerics.spectral import Project, SphericalMask
from specflow.physics import flows
from specflow.physics.kinematics import (
    StrainRatePhysical,
    StrainRateTensorPhysical,
    VelocityGradientPhysical,
)
from specflow.physics.rheology import (
    CarreauStressPhysical,
    CarreauViscosityPhysical,
    ResidualDissipationPhysical,
    ResolvedDissipationPhysical,
    SmagorinskyStressPhysical,
    SmagorinskyViscosityPhysical,
)
from specflow.physics.spectra import BudgetSpectrum, MeanViscosityBudgetSpectrum
from specflow.terms import (
    Diffusion,
    StressClosure,
    StressClosureCarreau,
    StressClosureSmagorinsky,
)

POINTS = 12
LENGTH = 3.0
COEFFICIENT = 0.17
WIDTH = LENGTH / POINTS
TOLERANCE = 1e-12
ZERO_SHEAR = 0.2
INFINITE_SHEAR = 0.05
TIME_CONSTANT = 1.3
POWER_INDEX = 0.5


def make_mesh() -> Mesh:
    return Mesh(POINTS, LENGTH, 3)


def band_limited_velocity_spectral(mesh: Mesh) -> torch.Tensor:
    generator = torch.Generator().manual_seed(0)
    shape = (mesh.dimension, *mesh.physical_shape)
    field_physical = torch.randn(shape, generator=generator, dtype=mesh.dtype)
    field_spectral = mesh.decomposition.to_spectral(field_physical)
    band = evaluate(SphericalMask(TwoThirdsProduct.radius), mesh)
    return evaluate(Project(Capture("field", field_spectral * band)), mesh)


def taylor_green_spectral(mesh: Mesh) -> torch.Tensor:
    return mesh.decomposition.to_spectral(flows.taylor_green_3d_physical(mesh))


def contribution(
    closure: StressClosure | Diffusion,
    mesh: Mesh,
    velocity_spectral: torch.Tensor,
) -> torch.Tensor:
    state = State(mesh, ["velocity"])
    equation = Equation("velocity", [closure], projection=Project)
    expression = equation.contribution(closure, state, state["time"])
    return evaluate(
        expression, mesh, state.populate({"velocity": velocity_spectral}, 0.0)
    )


def smagorinsky(
    coefficient: float, filter_spectral: Expression | None
) -> StressClosureSmagorinsky:
    return StressClosureSmagorinsky(
        velocity="velocity",
        coefficient=coefficient,
        width=WIDTH,
        filter_spectral=filter_spectral,
    )


@pytest.mark.parametrize(
    "filter_spectral", [None, SphericalMask(TwoThirdsProduct.radius)]
)
def test_smagorinsky_at_a_zero_coefficient_contributes_exactly_zero(
    filter_spectral: Expression | None,
) -> None:
    mesh = make_mesh()
    velocity_spectral = band_limited_velocity_spectral(mesh)
    closure = smagorinsky(0.0, filter_spectral)

    c_spectral = contribution(closure, mesh, velocity_spectral)

    assert torch.count_nonzero(c_spectral).item() == 0


@pytest.mark.quick
def test_the_smagorinsky_budget_closes_on_minus_its_residual_dissipation() -> None:
    mesh = make_mesh()
    velocity_spectral = band_limited_velocity_spectral(mesh)
    closure = smagorinsky(COEFFICIENT, SphericalMask(TwoThirdsProduct.radius))
    c_spectral = contribution(closure, mesh, velocity_spectral)

    velocity = Capture("velocity", velocity_spectral)
    budget = BudgetSpectrum(velocity, Capture("contribution", c_spectral))
    integral = evaluate(ShellIntegral(budget), mesh).item()
    gradient_physical = VelocityGradientPhysical(velocity)
    stress_physical = SmagorinskyStressPhysical(gradient_physical, COEFFICIENT, WIDTH)
    dissipation_physical = ResidualDissipationPhysical(
        stress_physical, gradient_physical
    )
    rate = evaluate(VolumeAverage(dissipation_physical), mesh).item()

    assert rate > 0
    assert integral == pytest.approx(-rate, rel=TOLERANCE)


def test_the_strain_rate_and_eddy_viscosity_match_the_taylor_green_vortex() -> None:
    mesh = make_mesh()
    velocity_spectral = taylor_green_spectral(mesh)
    velocity = Capture("velocity", velocity_spectral)
    gradient_physical = VelocityGradientPhysical(velocity)

    strain_rate = evaluate(
        StrainRatePhysical(StrainRateTensorPhysical(gradient_physical)), mesh
    )
    viscosity = evaluate(
        SmagorinskyViscosityPhysical(gradient_physical, COEFFICIENT, WIDTH), mesh
    )

    x, y, z = mesh.coordinates().mul(2 * math.pi / mesh.length)
    diagonal = torch.cos(x) * torch.cos(y) * torch.cos(z)
    shear_x = 0.5 * torch.sin(x) * torch.cos(y) * torch.sin(z)
    shear_y = 0.5 * torch.cos(x) * torch.sin(y) * torch.sin(z)
    scale = 2 * math.pi / mesh.length
    expected = 2 * scale * (diagonal**2 + shear_x**2 + shear_y**2).sqrt()
    torch.testing.assert_close(strain_rate, expected, rtol=0.0, atol=1e-13)
    expected_viscosity = (COEFFICIENT * WIDTH) ** 2 * expected
    torch.testing.assert_close(viscosity, expected_viscosity, rtol=0.0, atol=1e-15)


def carreau(
    power_index: float, filter_spectral: Expression | None
) -> StressClosureCarreau:
    return StressClosureCarreau(
        velocity="velocity",
        zero_shear_viscosity=ZERO_SHEAR,
        infinite_shear_viscosity=INFINITE_SHEAR,
        time_constant=TIME_CONSTANT,
        power_index=power_index,
        filter_spectral=filter_spectral,
    )


@pytest.mark.parametrize(
    "filter_spectral", [None, SphericalMask(TwoThirdsProduct.radius)]
)
def test_carreau_at_a_unit_power_index_is_diffusion_of_the_excess_viscosity(
    filter_spectral: Expression | None,
) -> None:
    mesh = make_mesh()
    velocity_spectral = band_limited_velocity_spectral(mesh)
    closure = carreau(1.0, filter_spectral)
    diffusion = Diffusion(ZERO_SHEAR - INFINITE_SHEAR)

    c_spectral = contribution(closure, mesh, velocity_spectral)
    expected_spectral = contribution(diffusion, mesh, velocity_spectral)
    if filter_spectral is not None:
        expected_spectral = expected_spectral * evaluate(filter_spectral, mesh)

    scale = expected_spectral.abs().max().item()
    assert scale > 0
    torch.testing.assert_close(
        c_spectral, expected_spectral, rtol=0.0, atol=TOLERANCE * scale
    )


@pytest.mark.quick
def test_the_carreau_budget_closes_on_minus_its_resolved_dissipation() -> None:
    mesh = make_mesh()
    velocity_spectral = band_limited_velocity_spectral(mesh)
    closure = carreau(POWER_INDEX, SphericalMask(TwoThirdsProduct.radius))
    c_spectral = contribution(closure, mesh, velocity_spectral)

    velocity = Capture("velocity", velocity_spectral)
    budget = BudgetSpectrum(velocity, Capture("contribution", c_spectral))
    integral = evaluate(ShellIntegral(budget), mesh).item()
    gradient_physical = VelocityGradientPhysical(velocity)
    stress_physical = CarreauStressPhysical(
        gradient_physical, ZERO_SHEAR, INFINITE_SHEAR, TIME_CONSTANT, POWER_INDEX
    )
    dissipation_physical = ResolvedDissipationPhysical(
        stress_physical, gradient_physical
    )
    rate = evaluate(VolumeAverage(dissipation_physical), mesh).item()

    assert rate > 0
    assert integral == pytest.approx(-rate, rel=TOLERANCE)


def test_the_carreau_viscosity_matches_its_closed_form_and_its_limits() -> None:
    mesh = make_mesh()
    velocity = Capture("velocity", taylor_green_spectral(mesh))
    gradient_physical = VelocityGradientPhysical(velocity)
    strain_rate = evaluate(
        StrainRatePhysical(StrainRateTensorPhysical(gradient_physical)), mesh
    )

    def viscosity(time_constant: float) -> torch.Tensor:
        return evaluate(
            CarreauViscosityPhysical(
                gradient_physical,
                ZERO_SHEAR,
                INFINITE_SHEAR,
                time_constant,
                POWER_INDEX,
            ),
            mesh,
        )

    excess = ZERO_SHEAR - INFINITE_SHEAR
    expected = excess * (1 + (TIME_CONSTANT * strain_rate) ** 2) ** (
        (POWER_INDEX - 1) / 2
    )
    torch.testing.assert_close(viscosity(TIME_CONSTANT), expected, rtol=1e-13, atol=0.0)
    torch.testing.assert_close(
        viscosity(0.0), torch.full_like(strain_rate, excess), rtol=1e-13, atol=0.0
    )
    sheared = strain_rate > 1e-3
    assert sheared.any()
    assert viscosity(1e12)[sheared].max().item() < 1e-5 * excess


def test_carreau_at_a_unit_power_index_has_a_mean_viscosity_budget_only() -> None:
    mesh = make_mesh()
    closure = carreau(1.0, SphericalMask(TwoThirdsProduct.radius))
    diffusion = Diffusion(INFINITE_SHEAR)
    equation = Equation("velocity", [diffusion, closure], projection=Project)
    state = State(mesh, ["velocity"])
    velocity = state["velocity"]
    mean_viscosity = INFINITE_SHEAR + VolumeAverage(closure.viscosity_physical(state))
    closure_budget, diffusion_budget = (
        BudgetSpectrum(velocity, equation.contribution(term, state, state["time"]))
        for term in (closure, diffusion)
    )
    viscous_budget = closure_budget + diffusion_budget
    mean_budget = MeanViscosityBudgetSpectrum(velocity, mean_viscosity)
    requests = {
        "mean_viscosity": mean_viscosity,
        "viscous_budget": viscous_budget,
        "mean_budget": mean_budget,
        "fluctuating_budget": viscous_budget - mean_budget,
    }
    values = state.populate({"velocity": band_limited_velocity_spectral(mesh)}, 0.0)

    results = Plan(requests, mesh, name="viscous budget split").evaluate(values)

    scale = results["viscous_budget"].abs().max().item()
    assert scale > 0
    assert results["mean_viscosity"].item() == pytest.approx(ZERO_SHEAR, rel=TOLERANCE)
    torch.testing.assert_close(
        results["mean_budget"],
        results["viscous_budget"],
        rtol=0.0,
        atol=TOLERANCE * scale,
    )
    torch.testing.assert_close(
        results["fluctuating_budget"],
        torch.zeros_like(results["viscous_budget"]),
        rtol=0.0,
        atol=TOLERANCE * scale,
    )
