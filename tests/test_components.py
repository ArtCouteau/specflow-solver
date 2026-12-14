import pytest
import torch

from specflow.graph.expressions import Capture, Component, Derivative, Stack
from specflow.graph.plan import Plan, evaluate
from specflow.mesh import Mesh
from specflow.numerics.components import (
    ComponentSum,
    Contraction,
    Diagonal,
    Inner,
    OffDiagonal,
    SquaredNormVector,
)
from specflow.numerics.spectral import Divergence, Gradient

POINTS = 8
TOLERANCE = 1e-12
DIMENSIONS = [1, 2, 3]


def make_mesh(dimension: int) -> Mesh:
    return Mesh(POINTS, 2.0, dimension)


def random_spectral(mesh: Mesh, *shape: int, seed: int = 0) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    field = torch.randn(
        (*shape, *mesh.physical_shape), generator=generator, dtype=mesh.dtype
    )
    return mesh.decomposition.to_spectral(field)


@pytest.mark.quick
@pytest.mark.parametrize("leading", [(), (2,)])
def test_a_component_selects_from_the_last_component_axes(
    leading: tuple[int, ...],
) -> None:
    mesh = make_mesh(3)
    tensor = random_spectral(mesh, *leading, 3, 3)
    field = Capture("tensor", tensor)
    column = evaluate(Component(field, (1,)), mesh)
    entry = evaluate(Component(field, (2, 0)), mesh)
    assert torch.equal(column, tensor[..., :, 1, :, :, :])
    assert torch.equal(entry, tensor[..., 2, 0, :, :, :])
    assert torch.equal(evaluate(Component(field, ()), mesh), tensor)


@pytest.mark.quick
def test_a_stack_puts_scalar_components_on_a_new_last_component_axis() -> None:
    mesh = make_mesh(2)
    scalars = [random_spectral(mesh, seed=seed) for seed in range(2)]
    stack = Stack(tuple(Capture(f"s{i}", s) for i, s in enumerate(scalars)))
    assert torch.equal(evaluate(stack, mesh), torch.stack(scalars))


@pytest.mark.quick
def test_a_component_of_a_stack_is_the_stacked_operand_and_the_stack_is_not_built() -> (
    None
):
    mesh = make_mesh(2)
    scalars = [random_spectral(mesh, seed=seed) for seed in range(2)]
    captures = tuple(Capture(f"s{i}", s) for i, s in enumerate(scalars))
    plan = Plan(
        {"second": Component(Stack(captures), (1,))}, mesh, name="component of stack"
    )
    assert "Stack" not in plan.description(full=True)
    assert torch.equal(plan.evaluate({})["second"], scalars[1])


@pytest.mark.quick
@pytest.mark.parametrize("dimension", DIMENSIONS)
def test_a_derivative_is_i_kappa_j_times_the_field(dimension: int) -> None:
    mesh = make_mesh(dimension)
    scalar = random_spectral(mesh, seed=1)
    axis = dimension - 1
    result = evaluate(Derivative(Capture("f", scalar), axis=axis), mesh)
    expected = 1j * mesh.wavenumbers[axis] * scalar
    assert torch.allclose(result, expected, rtol=0, atol=TOLERANCE)


@pytest.mark.quick
@pytest.mark.parametrize("dimension", DIMENSIONS)
def test_the_divergence_of_a_vector_and_of_a_tensor_sum_over_the_last_axis(
    dimension: int,
) -> None:
    mesh = make_mesh(dimension)
    vector = random_spectral(mesh, 2, dimension, seed=2)
    tensor = random_spectral(mesh, dimension, dimension, seed=3)
    kappa = mesh.wavenumbers
    scalar = evaluate(Divergence(Capture("v", vector)), mesh)
    column = evaluate(Divergence(Capture("t", tensor)), mesh)
    assert torch.allclose(
        scalar, 1j * (vector * kappa).sum(-dimension - 1), rtol=0, atol=TOLERANCE
    )
    assert torch.allclose(
        column, 1j * (tensor * kappa).sum(-dimension - 1), rtol=0, atol=TOLERANCE
    )


@pytest.mark.quick
@pytest.mark.parametrize("dimension", DIMENSIONS)
def test_the_contractions_sum_over_components_with_leading_axes(
    dimension: int,
) -> None:
    mesh = make_mesh(dimension)
    a = random_spectral(mesh, 2, dimension, dimension, seed=4)
    b = random_spectral(mesh, 2, dimension, dimension, seed=5)
    fa, fb = Capture("a", a), Capture("b", b)
    d = dimension
    checks = {
        "inner": (Inner(fa, fb), (a * b).sum(-d - 1)),
        "contraction": (Contraction(fa, fb), (a * b).sum((-d - 2, -d - 1))),
        "component sum": (ComponentSum(fa), a.sum(-d - 1)),
        "norm": (SquaredNormVector(fa), a.abs().square().sum(-d - 1)),
        "diagonal": (Diagonal(fa), a.diagonal(0, -d - 2, -d - 1).movedim(-1, -d - 1)),
    }
    plan = Plan({k: e for k, (e, _) in checks.items()}, mesh, name="contractions")
    results = plan.evaluate({})
    for name, (_, expected) in checks.items():
        assert torch.allclose(results[name], expected, rtol=0, atol=TOLERANCE), name


@pytest.mark.quick
def test_the_off_diagonal_lists_the_pairs_in_row_major_order() -> None:
    mesh = make_mesh(3)
    tensor = random_spectral(mesh, 3, 3, seed=6)
    result = evaluate(OffDiagonal(Capture("t", tensor)), mesh)
    pairs = [(0, 1), (0, 2), (1, 0), (1, 2), (2, 0), (2, 1)]
    assert torch.equal(result, torch.stack([tensor[i, j] for i, j in pairs]))


@pytest.mark.quick
def test_no_product_of_a_contraction_is_a_node_of_its_own() -> None:
    mesh = make_mesh(3)
    gradient = Gradient(Capture("u", random_spectral(mesh, 3, seed=7)))
    plan = Plan(
        {"c": Contraction(gradient, gradient), "i": Inner(gradient, gradient)},
        mesh,
        name="contractions",
    )
    rows = plan.description(full=True).splitlines()
    assert all("fused" in row for row in rows if "Multiply" in row)
