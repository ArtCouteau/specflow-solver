import math

import torch

from specflow.graph.expressions import Expression, Input
from specflow.graph.plan import evaluate
from specflow.mesh import Mesh
from specflow.numerics.operations import Cross2D, Cross3D, Inner, Outer, Transpose

POINTS = 4
A, B = Input("a"), Input("b")


def make_mesh(dimension: int) -> Mesh:
    return Mesh(POINTS, 2 * math.pi, dimension)


def evaluated(
    expression: Expression, dimension: int, a: torch.Tensor, b: torch.Tensor
) -> torch.Tensor:
    return evaluate(expression, make_mesh(dimension), a=a, b=b)


def random_field(*shape: int, seed: int = 0) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(shape, generator=generator, dtype=torch.float64)


def unit_vectors(dimension: int) -> list[torch.Tensor]:
    spatial = dimension * (POINTS,)
    vectors: list[torch.Tensor] = []
    for component in range(dimension):
        vector = torch.zeros(dimension, *spatial, dtype=torch.float64)
        vector[component] = 1.0
        vectors.append(vector)
    return vectors


def test_inner_of_unit_vectors_is_the_kronecker_delta() -> None:
    vectors = unit_vectors(3)
    for i, e_i in enumerate(vectors):
        for j, e_j in enumerate(vectors):
            expected = torch.full((POINTS, POINTS, POINTS), float(i == j)).double()
            torch.testing.assert_close(evaluated(Inner(A, B), 3, e_i, e_j), expected)


def test_inner_with_a_unit_vector_picks_a_component_with_leading_axes() -> None:
    a = random_field(2, 3, POINTS, POINTS, POINTS, seed=0)
    e_x, e_y, _ = unit_vectors(3)
    result = evaluated(Inner(A, B), 3, a, e_y)
    assert result.shape == (2, POINTS, POINTS, POINTS)
    torch.testing.assert_close(result, a[:, 1])
    torch.testing.assert_close(evaluated(Inner(A, B), 3, e_x, a), a[:, 0])


def test_outer_of_unit_vectors_has_a_single_one() -> None:
    vectors = unit_vectors(2)
    for i, e_i in enumerate(vectors):
        for j, e_j in enumerate(vectors):
            expected = torch.zeros(2, 2, POINTS, POINTS, dtype=torch.float64)
            expected[i, j] = 1.0
            torch.testing.assert_close(evaluated(Outer(A, B), 2, e_i, e_j), expected)


def test_outer_contracts_and_transposes_as_a_dyad_with_leading_axes() -> None:
    a = random_field(2, 3, POINTS, POINTS, POINTS, seed=0)
    b = random_field(2, 3, POINTS, POINTS, POINTS, seed=1)
    outer = evaluated(Outer(A, B), 3, a, b)
    assert outer.shape == (2, 3, 3, POINTS, POINTS, POINTS)
    contracted = evaluated(Inner(A, B), 3, outer, b.unsqueeze(1))
    squares = evaluated(Inner(A, B), 3, b, b)
    torch.testing.assert_close(contracted, a * squares.unsqueeze(1))
    swapped = evaluated(Outer(A, B), 3, b, a)
    torch.testing.assert_close(evaluate(Transpose(A), make_mesh(3), a=outer), swapped)


def test_cross_2d_of_unit_vectors_is_one() -> None:
    e_x, e_y = unit_vectors(2)
    ones = torch.ones(POINTS, POINTS).double()
    torch.testing.assert_close(evaluated(Cross2D(A, B), 2, e_x, e_y), ones)
    torch.testing.assert_close(evaluated(Cross2D(A, B), 2, e_y, e_x), -ones)


def test_cross_2d_is_antisymmetric_with_leading_axes() -> None:
    a = random_field(3, 2, POINTS, POINTS, seed=0)
    b = random_field(3, 2, POINTS, POINTS, seed=1)
    result = evaluated(Cross2D(A, B), 2, a, b)
    assert result.shape == (3, POINTS, POINTS)
    torch.testing.assert_close(result, a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0])
    torch.testing.assert_close(evaluated(Cross2D(A, B), 2, b, a), -result)


def test_cross_3d_of_unit_vectors_is_right_handed() -> None:
    e_x, e_y, e_z = unit_vectors(3)
    torch.testing.assert_close(evaluated(Cross3D(A, B), 3, e_x, e_y), e_z)
    torch.testing.assert_close(evaluated(Cross3D(A, B), 3, e_y, e_z), e_x)
    torch.testing.assert_close(evaluated(Cross3D(A, B), 3, e_z, e_x), e_y)


def test_cross_3d_is_orthogonal_to_its_factors_with_leading_axes() -> None:
    a = random_field(2, 3, POINTS, POINTS, POINTS, seed=0)
    b = random_field(2, 3, POINTS, POINTS, POINTS, seed=1)
    result = evaluated(Cross3D(A, B), 3, a, b)
    assert result.shape == (2, 3, POINTS, POINTS, POINTS)
    zero = torch.zeros(2, POINTS, POINTS, POINTS, dtype=torch.float64)
    torch.testing.assert_close(evaluated(Inner(A, B), 3, result, a), zero)
    torch.testing.assert_close(evaluated(Inner(A, B), 3, result, b), zero)
    torch.testing.assert_close(evaluated(Cross3D(A, B), 3, b, a), -result)
