import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import override

import pytest
import torch

from specflow.equation import Equation
from specflow.graph.expressions import (
    Add,
    Constant,
    Divide,
    Expression,
    Input,
    Multiply,
    Negate,
    Operation,
    Power,
    Scale,
    Shift,
    Subtract,
)
from specflow.graph.plan import evaluate
from specflow.integrators import IFRK4, FixedTimeStep
from specflow.mesh import Mesh
from specflow.numerics.averages import Maximum, ParsevalSum, VolumeAverage
from specflow.numerics.dealiasing import TwoThirdsDealiasing
from specflow.numerics.decomposition import SerialDecomposition
from specflow.numerics.distributions import (
    Histogram,
    HistogramEdges,
    ProbabilityDensity,
    RawMoments,
    StandardizedMoments,
)
from specflow.numerics.operations import (
    Absolute,
    ComponentSum,
    Conjugate,
    Contraction,
    Cross2D,
    Cross3D,
    Curl2D,
    Curl3D,
    Diagonal,
    Divergence,
    Exp,
    Gradient,
    InfiniteUnlessPositive,
    Inner,
    Laplacian,
    OffDiagonal,
    Outer,
    ParsevalWeights,
    Plane,
    Project,
    RealInner,
    RealPart,
    RemoveMean,
    SphericalMask,
    SquaredNormScalar,
    SquaredNormVector,
    ToPhysical,
    ToSpectral,
    Transpose,
    WavenumbersSquared,
)
from specflow.numerics.shells import (
    ShellCounts,
    ShellIntegral,
    Shells,
    ShellSum,
    ShellWavenumbers,
    SpectralFlux,
    WithoutShellZero,
)
from specflow.physics.stochastic import StochasticProcess
from specflow.simulation import Simulation
from specflow.terms import (
    AdvectionDivergenceFormScalar,
    AdvectionDivergenceFormVector,
    Diffusion,
    ForcingOrnsteinUhlenbeck,
    NonlinearTerm,
)
from specflow.terms.forcing import ForcedModes, ShapedForcing

POINTS = 12
LENGTH = 2 * math.pi
TOLERANCE = 1e-12
TIME_STEP = 0.25
SEED = 3
LARGEST_FORCED_WAVENUMBER = 2.0

type Build = Callable[[Mesh], Expression]


def make_mesh(dimension: int = 3) -> Mesh:
    return Mesh(POINTS, LENGTH, dimension)


def random_velocity_spectral(mesh: Mesh, seed: int = 0) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    shape = (mesh.dimension, *mesh.physical_shape)
    field_physical = torch.randn(shape, generator=generator, dtype=mesh.dtype)
    return mesh.decomposition.to_spectral(field_physical)


def advection(mesh: Mesh) -> AdvectionDivergenceFormVector:
    return AdvectionDivergenceFormVector(
        TwoThirdsDealiasing(mesh), variable="velocity", velocity="velocity"
    )


def scalar_advection(mesh: Mesh) -> AdvectionDivergenceFormScalar:
    return AdvectionDivergenceFormScalar(
        TwoThirdsDealiasing(mesh), variable="scalar", velocity="velocity"
    )


def forcing(mesh: Mesh) -> ForcingOrnsteinUhlenbeck:
    return ForcingOrnsteinUhlenbeck(
        mesh, 0.5, 0.7, LARGEST_FORCED_WAVENUMBER, SEED, name="forcing"
    )


def started_forcing(mesh: Mesh) -> ForcingOrnsteinUhlenbeck:
    term = forcing(mesh)
    term.stochastic_process.start()
    return term


def navier_stokes(mesh: Mesh, forcing: ForcingOrnsteinUhlenbeck) -> Equation:
    terms = [Diffusion(0.05), advection(mesh), forcing]
    return Equation("velocity", terms, projection=Project)


def time_tensor(mesh: Mesh, time: float) -> torch.Tensor:
    return torch.tensor(time, dtype=mesh.dtype, device=mesh.device)


def operands(mesh: Mesh) -> dict[str, torch.Tensor]:
    velocity_spectral = random_velocity_spectral(mesh)
    velocity_physical = mesh.decomposition.to_physical(velocity_spectral)
    gradient_physical = evaluate(
        ToPhysical(Gradient(VELOCITY)), mesh, velocity=velocity_spectral
    )
    process = started_forcing(make_mesh()).stochastic_process
    generator = torch.Generator().manual_seed(1)
    return {
        "velocity": velocity_spectral,
        "other": random_velocity_spectral(mesh, seed=2),
        "velocity_physical": velocity_physical,
        "scalar": velocity_spectral[0].clone(),
        "scalar_physical": velocity_physical[0].clone(),
        "gradient_physical": gradient_physical,
        "spectrum": torch.randn(
            len(Shells().centres(mesh)), generator=generator, dtype=mesh.dtype
        ),
        "moments": torch.tensor([0.1, 1.2, 0.3, 4.0], dtype=mesh.dtype),
        "counts": torch.tensor([1, 2, 3, 4, 5, 1]),
        "edges": torch.linspace(-1.0, 1.0, 5, dtype=mesh.dtype),
        "values": process.values,
    }


VELOCITY = Input("velocity")
OTHER = Input("other")
VELOCITY_PHYSICAL = Input("velocity_physical")
SCALAR = Input("scalar")
SCALAR_PHYSICAL = Input("scalar_physical")
GRADIENT_PHYSICAL = Input("gradient_physical")
SPECTRUM = Input("spectrum")

OPERATIONS: dict[str, tuple[int, Build]] = {
    "add": (3, lambda mesh: Add(VELOCITY, OTHER)),
    "subtract": (3, lambda mesh: Subtract(VELOCITY, OTHER)),
    "multiply": (3, lambda mesh: Multiply(VELOCITY, OTHER)),
    "divide": (3, lambda mesh: Divide(VELOCITY, OTHER)),
    "negate": (3, lambda mesh: Negate(VELOCITY)),
    "scale": (3, lambda mesh: Scale(VELOCITY, 2.0)),
    "shift": (3, lambda mesh: Shift(VELOCITY, 1.0)),
    "power": (3, lambda mesh: Power(VELOCITY_PHYSICAL, 2.0)),
    "exp": (3, lambda mesh: Exp(SCALAR_PHYSICAL)),
    "absolute": (3, lambda mesh: Absolute(VELOCITY)),
    "squared norm scalar": (3, lambda mesh: SquaredNormScalar(SCALAR)),
    "conjugate": (3, lambda mesh: Conjugate(VELOCITY)),
    "real part": (3, lambda mesh: RealPart(VELOCITY)),
    "constant": (3, lambda mesh: Constant(0.5)),
    "infinite unless positive": (
        3,
        lambda mesh: InfiniteUnlessPositive(SCALAR_PHYSICAL, SCALAR_PHYSICAL),
    ),
    "inner": (3, lambda mesh: Inner(VELOCITY_PHYSICAL, VELOCITY_PHYSICAL)),
    "outer": (3, lambda mesh: Outer(VELOCITY_PHYSICAL, VELOCITY_PHYSICAL)),
    "contraction": (3, lambda mesh: Contraction(GRADIENT_PHYSICAL, GRADIENT_PHYSICAL)),
    "transpose": (3, lambda mesh: Transpose(GRADIENT_PHYSICAL)),
    "diagonal": (3, lambda mesh: Diagonal(GRADIENT_PHYSICAL)),
    "off diagonal": (3, lambda mesh: OffDiagonal(GRADIENT_PHYSICAL)),
    "component sum": (3, lambda mesh: ComponentSum(VELOCITY_PHYSICAL)),
    "squared norm vector": (3, lambda mesh: SquaredNormVector(VELOCITY)),
    "real inner": (3, lambda mesh: RealInner(VELOCITY, OTHER)),
    "cross 2d": (2, lambda mesh: Cross2D(VELOCITY_PHYSICAL, VELOCITY_PHYSICAL)),
    "cross 3d": (3, lambda mesh: Cross3D(VELOCITY_PHYSICAL, VELOCITY_PHYSICAL)),
    "to physical": (3, lambda mesh: ToPhysical(VELOCITY)),
    "to spectral": (3, lambda mesh: ToSpectral(VELOCITY_PHYSICAL)),
    "gradient": (3, lambda mesh: Gradient(VELOCITY)),
    "divergence": (3, lambda mesh: Divergence(VELOCITY)),
    "laplacian": (3, lambda mesh: Laplacian(VELOCITY)),
    "curl 2d": (2, lambda mesh: Curl2D(VELOCITY)),
    "curl 3d": (3, lambda mesh: Curl3D(VELOCITY)),
    "project": (3, lambda mesh: Project(VELOCITY)),
    "remove mean": (3, lambda mesh: RemoveMean(VELOCITY)),
    "wavenumbers squared": (3, lambda mesh: WavenumbersSquared()),
    "parseval weights": (3, lambda mesh: ParsevalWeights()),
    "spherical mask": (3, lambda mesh: SphericalMask(4.0)),
    "plane": (3, lambda mesh: Plane(VELOCITY_PHYSICAL)),
    "volume average": (3, lambda mesh: VolumeAverage(VELOCITY_PHYSICAL)),
    "parseval sum": (3, lambda mesh: ParsevalSum(SCALAR)),
    "maximum": (3, lambda mesh: Maximum(SCALAR_PHYSICAL)),
    "raw moments": (3, lambda mesh: RawMoments(SCALAR_PHYSICAL)),
    "histogram edges": (3, lambda mesh: HistogramEdges(3.0, 4)),
    "histogram": (3, lambda mesh: Histogram(SCALAR_PHYSICAL, 3.0, 4)),
    "standardized moments": (3, lambda mesh: StandardizedMoments(Input("moments"))),
    "probability density": (
        3,
        lambda mesh: ProbabilityDensity(Input("counts"), Input("edges")),
    ),
    "shell sum": (3, lambda mesh: ShellSum(SCALAR, Shells())),
    "shell integral": (3, lambda mesh: ShellIntegral(SPECTRUM, Shells())),
    "spectral flux": (3, lambda mesh: SpectralFlux(SPECTRUM, Shells())),
    "without shell zero": (3, lambda mesh: WithoutShellZero(SPECTRUM)),
    "shell wavenumbers": (3, lambda mesh: ShellWavenumbers(Shells())),
    "shell counts": (3, lambda mesh: ShellCounts(Shells())),
    "shaped forcing": (
        3,
        lambda mesh: ShapedForcing(
            Input("values"), ForcedModes(mesh, LARGEST_FORCED_WAVENUMBER)
        ),
    ),
}

type BuildTerm = Callable[[Mesh], tuple[NonlinearTerm, Sequence[StochasticProcess]]]


def advection_and_processes(
    mesh: Mesh,
) -> tuple[NonlinearTerm, Sequence[StochasticProcess]]:
    return advection(mesh), ()


def scalar_advection_and_processes(
    mesh: Mesh,
) -> tuple[NonlinearTerm, Sequence[StochasticProcess]]:
    return scalar_advection(mesh), ()


def forcing_and_processes(
    mesh: Mesh,
) -> tuple[NonlinearTerm, Sequence[StochasticProcess]]:
    term = started_forcing(mesh)
    return term, (term.stochastic_process,)


TERMS: dict[str, BuildTerm] = {
    "advection": advection_and_processes,
    "scalar advection": scalar_advection_and_processes,
    "forcing": forcing_and_processes,
}

DERIVATIVES: dict[str, Callable[[Expression], Expression]] = {
    "gradient": Gradient,
    "divergence": Divergence,
    "curl": Curl3D,
}


@pytest.mark.parametrize("name", OPERATIONS)
def test_no_operation_modifies_its_operands(name: str) -> None:
    dimension, build = OPERATIONS[name]
    mesh = make_mesh(dimension)
    inputs = operands(mesh)
    originals = {key: tensor.clone() for key, tensor in inputs.items()}

    evaluate(build(mesh), mesh, **inputs)

    for key, tensor in inputs.items():
        assert torch.equal(tensor, originals[key]), key


@pytest.mark.parametrize("name", TERMS)
def test_no_term_modifies_the_state(name: str) -> None:
    mesh = make_mesh()
    term, processes = TERMS[name](mesh)
    velocity_spectral = random_velocity_spectral(mesh)
    scalar_spectral = random_velocity_spectral(mesh, seed=1)[0]
    originals = velocity_spectral.clone(), scalar_spectral.clone()
    values = {p.name: p.values for p in processes}

    state = {"velocity": VELOCITY, "scalar": SCALAR}
    contribution = term.contribution(state, Input("time"))
    evaluate(
        contribution,
        mesh,
        velocity=velocity_spectral,
        scalar=scalar_spectral,
        time=time_tensor(mesh, 0.0),
        **values,
    )

    assert torch.equal(velocity_spectral, originals[0])
    assert torch.equal(scalar_spectral, originals[1])


def test_no_run_modifies_its_initial_state() -> None:
    mesh = make_mesh()
    velocity_spectral = random_velocity_spectral(mesh)
    original = velocity_spectral.clone()
    term = forcing(mesh)
    simulation = Simulation(
        mesh,
        [navier_stokes(mesh, term)],
        IFRK4(FixedTimeStep(0.05)),
        stochastic_processes=[term.stochastic_process],
    )

    simulation.run({"velocity": velocity_spectral}, 0.1)

    assert torch.equal(velocity_spectral, original)


@pytest.mark.parametrize("axis", [0, 1, 2])
@pytest.mark.parametrize("derivative", DERIVATIVES.values(), ids=DERIVATIVES.keys())
def test_every_derivative_of_a_nyquist_mode_is_zero(
    derivative: Callable[[Expression], Expression], axis: int
) -> None:
    mesh = make_mesh()
    integers = torch.tensor(
        [mesh.points // 2 if a == axis else 0 for a in range(3)], dtype=mesh.dtype
    )
    phase = (integers.reshape(3, 1, 1, 1) * mesh.coordinates).sum(0)
    nyquist_physical = torch.cos(2 * math.pi / mesh.length * phase).expand(
        3, -1, -1, -1
    )
    nyquist_spectral = mesh.decomposition.to_spectral(nyquist_physical)

    result = evaluate(derivative(VELOCITY), mesh, velocity=nyquist_spectral)

    assert result.abs().max().item() <= TOLERANCE


@dataclass(frozen=True)
class CountingDecomposition(SerialDecomposition):
    """A serial decomposition that records each transform to physical space."""

    transforms: list[int] = field(default_factory=list[int], compare=False)

    @override
    def to_physical(self, field_spectral: torch.Tensor) -> torch.Tensor:
        self.transforms.append(field_spectral.ndim)
        return super().to_physical(field_spectral)


def test_a_field_passed_as_both_factors_is_transformed_once() -> None:
    decomposition = CountingDecomposition(POINTS, 3)
    mesh = Mesh(
        POINTS, LENGTH, 3, decomposition=lambda points, dimension: decomposition
    )
    dealiasing = TwoThirdsDealiasing(mesh)
    field_spectral = random_velocity_spectral(mesh)[0]
    square = dealiasing.product(Multiply, Input("field"), Input("field"))
    decomposition.transforms.clear()

    square_spectral = evaluate(square, mesh, field=field_spectral)

    assert len(decomposition.transforms) == 1
    product = dealiasing.product(Multiply, Input("first"), Input("second"))
    expected = evaluate(
        product, mesh, first=field_spectral, second=field_spectral.clone()
    )
    torch.testing.assert_close(square_spectral, expected, rtol=0, atol=TOLERANCE)


class Counter(StochasticProcess):
    """Counts its advances in its first value and their time in its second."""

    def __init__(self) -> None:
        super().__init__("counter", 2, torch.float64, SEED)

    @override
    def _draw_initial(self) -> None:
        self.values.zero_()

    @override
    def advance(self, time_step: float) -> None:
        self.values[0] += 1
        self.values[1] += time_step


@dataclass(frozen=True)
class CountAtTheMean(Operation):
    """The count of a counter's values on the mean of a spectral scalar, else zero."""

    values: Expression
    scalar_spectral: Expression

    @override
    def compute(
        self, mesh: Mesh, values: torch.Tensor, scalar_spectral: torch.Tensor
    ) -> torch.Tensor:
        contribution = torch.zeros_like(scalar_spectral)
        contribution[..., 0] = values[0]
        return contribution


class Counted(NonlinearTerm):
    """Adds the count of its counter to the mean of the scalar."""

    def __init__(self, counter: Counter) -> None:
        self._counter = counter

    @override
    def contribution(
        self, state: Mapping[str, Expression], time: Expression
    ) -> Expression:
        return CountAtTheMean(Input(self._counter.name), state["scalar"])


@pytest.mark.parametrize("readers", [1, 2])
def test_a_process_is_frozen_over_a_step_and_advanced_once_after_it(
    readers: int,
) -> None:
    mesh = Mesh(8, LENGTH, 1)
    counter = Counter()
    terms = [Counted(counter) for _ in range(readers)]
    equation = Equation("scalar", terms)
    simulation = Simulation(
        mesh,
        [equation],
        IFRK4(FixedTimeStep(TIME_STEP)),
        stochastic_processes=[counter],
    )
    initial = {"scalar": torch.zeros(mesh.spectral_shape, dtype=mesh.complex_dtype)}

    final = simulation.run(initial, 1.0)

    expected_mean = readers * TIME_STEP * (0 + 1 + 2 + 3)
    assert math.isclose(final["scalar"][0].real.item(), expected_mean, rel_tol=1e-15)
    assert torch.equal(counter.values, torch.tensor([4.0, 1.0], dtype=torch.float64))


def test_the_forcing_is_frozen_over_the_stages_of_a_step() -> None:
    mesh = make_mesh()
    term = started_forcing(mesh)
    process = term.stochastic_process
    contribution = term.contribution({}, Input("time"))

    def evaluated(time: float) -> torch.Tensor:
        time_input = time_tensor(mesh, time)
        return evaluate(contribution, mesh, forcing=process.values, time=time_input)

    first = evaluated(0.0)
    again = evaluated(0.3)
    process.advance(0.1)
    advanced = evaluated(0.3)

    assert torch.equal(again, first)
    assert not torch.equal(advanced, first)
