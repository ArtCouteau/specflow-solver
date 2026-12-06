import math

import torch

from specflow.graph.expressions import Expression, Input
from specflow.graph.plan import Plan
from specflow.mesh import Mesh
from specflow.numerics.decomposition import SerialDecomposition
from specflow.numerics.operations import Plane, ToPhysical
from specflow.physics import flows
from specflow.physics.energetics import DissipationPhysical, EnstrophyPhysical
from specflow.physics.kinematics import VelocityGradientPhysical, VorticitySpectral

POINTS = 8
VISCOSITY = 0.01
AXIS = 1
INDEX = 3


def test_the_planes_of_the_3d_taylor_green_vortex_match_their_closed_forms() -> None:
    mesh = Mesh(POINTS, 2 * math.pi, 3, SerialDecomposition(POINTS, 3))
    velocity_physical = flows.taylor_green_3d_physical(mesh)
    velocity = Input("velocity")
    vorticity_physical = ToPhysical(VorticitySpectral(velocity))
    fields: dict[str, Expression] = {
        "velocity": ToPhysical(velocity),
        "vorticity": vorticity_physical,
        "dissipation": DissipationPhysical(
            VelocityGradientPhysical(velocity), VISCOSITY
        ),
        "enstrophy": EnstrophyPhysical(vorticity_physical),
    }
    requests = {
        f"{name}_plane": Plane(field, axis=AXIS, index=INDEX)
        for name, field in fields.items()
    }
    plan = Plan(requests, mesh, name="planes")

    planes = plan.evaluate(velocity=mesh.decomposition.to_spectral(velocity_physical))

    sin_x, sin_y, sin_z = torch.sin(mesh.coordinates).select(AXIS + 1, INDEX)
    cos_x, cos_y, cos_z = torch.cos(mesh.coordinates).select(AXIS + 1, INDEX)
    vorticity = torch.stack(
        [-cos_x * sin_y * sin_z, -sin_x * cos_y * sin_z, 2 * sin_x * sin_y * cos_z]
    )
    strain_squared = (
        2 * (cos_x * cos_y * cos_z) ** 2
        + 0.5 * (sin_x * cos_y * sin_z) ** 2
        + 0.5 * (cos_x * sin_y * sin_z) ** 2
    )
    expected = {
        "velocity_plane": velocity_physical.select(AXIS + 1, INDEX),
        "vorticity_plane": vorticity,
        "dissipation_plane": 2 * VISCOSITY * strain_squared,
        "enstrophy_plane": 0.5 * vorticity.square().sum(dim=0),
    }
    for name, plane in planes.items():
        torch.testing.assert_close(plane, expected[name], rtol=0.0, atol=1e-14)
