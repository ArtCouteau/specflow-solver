import math

import torch

from specflow.graph.expressions import Capture
from specflow.graph.plan import Plan
from specflow.mesh import Mesh
from specflow.physics.anisotropy import BarycentricWeights
from specflow.physics.energetics import ReynoldsStress
from specflow.physics.flows import taylor_green_3d_physical
from specflow.physics.spectra import ReynoldsStressSpectrum

POINTS = 12
TOLERANCE = 1e-14


def make_mesh() -> Mesh:
    return Mesh(POINTS, 2 * math.pi, 3)


def weights_of_velocity(
    mesh: Mesh, velocity_physical: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    velocity = Capture("velocity", mesh.decomposition.to_spectral(velocity_physical))
    results = Plan(
        {
            "weights": BarycentricWeights(ReynoldsStress(velocity)),
            "weights_spectrum": BarycentricWeights(ReynoldsStressSpectrum(velocity)),
        },
        mesh,
        name="barycentric weights",
    ).evaluate({})
    return results["weights"], results["weights_spectrum"]


def assert_corner(
    mesh: Mesh, velocity_physical: torch.Tensor, shell: int, corner: tuple[float, ...]
) -> None:
    weights, weights_spectrum = weights_of_velocity(mesh, velocity_physical)

    expected = torch.tensor(corner, dtype=mesh.dtype)
    expected_spectrum = torch.zeros_like(weights_spectrum)
    expected_spectrum[:, shell] = expected
    torch.testing.assert_close(weights, expected, rtol=0, atol=TOLERANCE)
    torch.testing.assert_close(
        weights_spectrum, expected_spectrum, rtol=0, atol=TOLERANCE
    )


def test_the_abc_flow_with_equal_coefficients_is_isotropic() -> None:
    mesh = make_mesh()
    x, y, z = mesh.coordinates()
    velocity_physical = torch.stack(
        [
            torch.sin(z) + torch.cos(y),
            torch.sin(x) + torch.cos(z),
            torch.sin(y) + torch.cos(x),
        ]
    )

    assert_corner(mesh, velocity_physical, 1, (0.0, 0.0, 1.0))


def test_the_taylor_green_vortex_is_two_component() -> None:
    mesh = make_mesh()

    assert_corner(mesh, taylor_green_3d_physical(mesh), 2, (0.0, 1.0, 0.0))


def test_the_shear_wave_is_one_component() -> None:
    mesh = make_mesh()
    y = mesh.coordinates()[1]
    velocity_physical = torch.stack(
        [torch.sin(y), torch.zeros_like(y), torch.zeros_like(y)]
    )

    assert_corner(mesh, velocity_physical, 1, (1.0, 0.0, 0.0))


def test_the_weights_do_not_depend_on_the_frame() -> None:
    generator = torch.Generator().manual_seed(0)
    mesh = make_mesh()
    velocity_physical = torch.randn(
        3, *mesh.physical_shape, generator=generator, dtype=mesh.dtype
    )
    velocity = Capture("velocity", mesh.decomposition.to_spectral(velocity_physical))
    stress = Plan({"stress": ReynoldsStress(velocity)}, mesh, name="stress").evaluate(
        {}
    )["stress"]
    rotation, _ = torch.linalg.qr(
        torch.randn(3, 3, generator=generator, dtype=mesh.dtype)
    )
    if torch.linalg.det(rotation) < 0:
        rotation[:, 0] = -rotation[:, 0]
    pairs = torch.tensor([[0, 3, 4], [3, 1, 5], [4, 5, 2]])
    rotated_tensor = rotation @ stress[pairs] @ rotation.T
    rotated = rotated_tensor[(0, 1, 2, 0, 0, 1), (0, 1, 2, 1, 2, 2)]

    results = Plan(
        {
            "weights": BarycentricWeights(Capture("stress", stress)),
            "rotated": BarycentricWeights(Capture("rotated", rotated)),
        },
        mesh,
        name="frames",
    ).evaluate({})

    torch.testing.assert_close(
        results["weights"], results["rotated"], rtol=0, atol=TOLERANCE
    )
