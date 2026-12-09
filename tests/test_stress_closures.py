import math

import pytest
import torch

from specflow.equation import Equation
from specflow.graph.expressions import Capture, Expression
from specflow.graph.plan import evaluate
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
    ResidualDissipationPhysical,
    SmagorinskyStressPhysical,
    SmagorinskyViscosityPhysical,
)
from specflow.physics.spectra import BudgetSpectrum
from specflow.terms import StressClosureSmagorinsky

POINTS = 12
LENGTH = 3.0
COEFFICIENT = 0.17
WIDTH = LENGTH / POINTS
TOLERANCE = 1e-12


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
    closure: StressClosureSmagorinsky,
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

    x, y, z = mesh.coordinates.mul(2 * math.pi / mesh.length)
    diagonal = torch.cos(x) * torch.cos(y) * torch.cos(z)
    shear_x = 0.5 * torch.sin(x) * torch.cos(y) * torch.sin(z)
    shear_y = 0.5 * torch.cos(x) * torch.sin(y) * torch.sin(z)
    scale = 2 * math.pi / mesh.length
    expected = 2 * scale * (diagonal**2 + shear_x**2 + shear_y**2).sqrt()
    torch.testing.assert_close(strain_rate, expected, rtol=0.0, atol=1e-13)
    expected_viscosity = (COEFFICIENT * WIDTH) ** 2 * expected
    torch.testing.assert_close(viscosity, expected_viscosity, rtol=0.0, atol=1e-15)
