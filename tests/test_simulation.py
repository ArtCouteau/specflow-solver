import math
from collections.abc import Sequence

import torch

from specflow.decomposition import SerialDecomposition
from specflow.equation import Equation
from specflow.integrators import IFRK4, FixedTimeStep
from specflow.mesh import Mesh
from specflow.simulation import Simulation
from specflow.terms import Diffusion


def make_mesh(dimension: int = 1) -> Mesh:
    return Mesh(8, 2 * math.pi, dimension, SerialDecomposition(8, dimension))


def make_simulation(mesh: Mesh, equations: Sequence[Equation]) -> Simulation:
    return Simulation(mesh, equations, IFRK4(FixedTimeStep(0.1)))


def scalar_equation(mesh: Mesh) -> Equation:
    return Equation("transport", "scalar", [Diffusion(mesh, "scalar", 0.1)])


def zeros_spectral(mesh: Mesh, *components: int) -> torch.Tensor:
    shape = (*components, *mesh.spectral_shape)
    return torch.zeros(shape, dtype=mesh.complex_dtype)


def test_a_run_leaves_the_initial_state_untouched() -> None:
    mesh = make_mesh()
    scalar_physical = torch.cos(mesh.coordinates[0])
    initial = {"scalar": mesh.decomposition.to_spectral(scalar_physical)}
    copy = initial["scalar"].clone()

    final = make_simulation(mesh, [scalar_equation(mesh)]).run(initial, 0.3)

    assert torch.equal(initial["scalar"], copy)
    assert not torch.equal(final["scalar"], copy)
    assert final["scalar"].is_inference()


def test_leading_axes_are_free() -> None:
    mesh = make_mesh()
    initial = {"scalar": zeros_spectral(mesh, 3)}

    final = make_simulation(mesh, [scalar_equation(mesh)]).run(initial, 0.1)

    assert final["scalar"].shape == initial["scalar"].shape


def gradient_velocity_spectral(mesh: Mesh) -> torch.Tensor:
    x, y = mesh.coordinates
    potential_physical = torch.sin(x) * torch.cos(2 * y)
    return mesh.gradient(mesh.decomposition.to_spectral(potential_physical))


def test_a_divergence_free_initial_state_runs() -> None:
    mesh = make_mesh(2)
    equation = Equation("momentum", "velocity", [], projection=mesh.project)
    simulation = make_simulation(mesh, [equation])
    velocity_spectral = mesh.project(gradient_velocity_spectral(mesh).flip(-3))

    final = simulation.run({"velocity": velocity_spectral}, 0.1)

    assert torch.equal(final["velocity"], velocity_spectral)


def test_an_unprojected_variable_need_not_be_divergence_free() -> None:
    mesh = make_mesh(2)
    simulation = make_simulation(mesh, [Equation("momentum", "velocity", [])])
    velocity_spectral = gradient_velocity_spectral(mesh)

    final = simulation.run({"velocity": velocity_spectral}, 0.1)

    assert torch.equal(final["velocity"], velocity_spectral)
