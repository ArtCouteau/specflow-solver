import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import override

import h5py
import pytest
import torch

from specflow import flows
from specflow.catalogue import (
    Constant,
    Context,
    Diagnostic,
    Field,
    Histogram,
    Moments,
    Physical,
    Slice,
    Spectral,
    Time,
    ToPhysical,
    Variable,
    resolve,
)
from specflow.decomposition import SerialDecomposition
from specflow.equation import Equation
from specflow.integrators import IFRK4, FixedTimeStep
from specflow.mesh import Mesh
from specflow.outputs import Outputs
from specflow.processing.diagnostics import longitudinal_derivatives
from specflow.processing.distributions import histogram, raw_moments
from specflow.processing.spectra import Shells
from specflow.simulation import Simulation
from specflow.terms import Diffusion

POINTS = 16
LENGTH = 2 * math.pi
VISCOSITY = 0.1
VELOCITY = Variable("velocity")


def make_mesh(dtype: torch.dtype = torch.float64) -> Mesh:
    return Mesh(POINTS, LENGTH, 2, SerialDecomposition(POINTS, 2), dtype=dtype)


def taylor_green(mesh: Mesh) -> torch.Tensor:
    velocity_physical = flows.taylor_green_2d_physical(mesh, VISCOSITY, 0)
    return mesh.decomposition.to_spectral(velocity_physical)


def run_at_time_0(
    path: Path,
    expressions: dict[str, Diagnostic],
    dtype: torch.dtype = torch.float64,
) -> None:
    mesh = make_mesh(dtype)
    outputs = Outputs(path, 1.0, expressions=[expressions])
    equation = Equation("momentum", "velocity", [Diffusion(mesh, "velocity", 0.1)])
    simulation = Simulation(mesh, [equation], IFRK4(FixedTimeStep(0.1)), outputs)
    simulation.run({"velocity": taylor_green(mesh)}, 0.0)


@dataclass(frozen=True)
class Read:
    value: torch.Tensor
    attrs: dict[str, torch.Tensor]


def read(path: Path, name: str) -> Read:
    (snapshot_path,) = sorted(path.glob("snapshot_*.h5"))
    with h5py.File(snapshot_path, "r") as snapshot:
        dataset = snapshot[f"diagnostics/{name}"]
        assert isinstance(dataset, h5py.Dataset)
        attrs = {str(key): torch.as_tensor(dataset.attrs[key]) for key in dataset.attrs}
        return Read(torch.as_tensor(dataset[()]), attrs)


@dataclass
class Counter:
    calls: int = 0


@dataclass(frozen=True)
class LongitudinalDerivatives(Field[Physical]):
    velocity: Field[Spectral]
    counter: Counter = field(default_factory=Counter, compare=False, hash=False)

    @property
    @override
    def space(self) -> type[Physical]:
        return Physical

    @property
    @override
    def inputs(self) -> tuple[Diagnostic, ...]:
        return (self.velocity,)

    @override
    def compute(self, inputs: Sequence[torch.Tensor], context: Context) -> torch.Tensor:
        self.counter.calls += 1
        return longitudinal_derivatives(context.mesh, inputs[0])


def test_the_moments_of_the_longitudinal_derivatives_match_the_processing_function(
    tmp_path: Path,
) -> None:
    derivatives = LongitudinalDerivatives(VELOCITY)

    run_at_time_0(
        tmp_path,
        {"moments": Moments(derivatives), "moments_6": Moments(derivatives, 6)},
    )

    mesh = make_mesh()
    expected = longitudinal_derivatives(mesh, taylor_green(mesh))
    moments = read(tmp_path, "moments").value
    assert moments.shape == (4, 2)
    torch.testing.assert_close(moments, raw_moments(mesh, expected))
    torch.testing.assert_close(
        read(tmp_path, "moments_6").value, raw_moments(mesh, expected, 6)
    )


def test_the_histogram_of_the_longitudinal_derivatives_matches_the_processing_function(
    tmp_path: Path,
) -> None:
    run_at_time_0(
        tmp_path,
        {"counts": Histogram(LongitudinalDerivatives(VELOCITY), -0.5, 0.75, 5)},
    )

    mesh = make_mesh()
    expected = longitudinal_derivatives(mesh, taylor_green(mesh))
    edges = torch.linspace(-0.5, 0.75, 6, dtype=torch.float64)
    counts = read(tmp_path, "counts")
    assert counts.value.shape == (2, 7)
    assert counts.value[:, 0].sum() > 0
    assert counts.value[:, -1].sum() > 0
    torch.testing.assert_close(counts.value, histogram(mesh, expected, edges))
    torch.testing.assert_close(counts.attrs["edges"], edges)


def test_the_moments_and_the_histogram_of_one_field_share_its_computation(
    tmp_path: Path,
) -> None:
    counter = Counter()
    run_at_time_0(
        tmp_path,
        {
            "moments": Moments(LongitudinalDerivatives(VELOCITY, counter)),
            "counts": Histogram(
                LongitudinalDerivatives(VELOCITY, counter), -1.0, 1.0, 8
            ),
        },
    )

    assert counter.calls == 1


@pytest.mark.parametrize(("axis", "index"), [(0, 3), (1, 11)])
def test_a_slice_matches_the_field_at_its_position_and_holds_its_axis_and_index(
    tmp_path: Path, axis: int, index: int
) -> None:
    run_at_time_0(tmp_path, {"cut": Slice(ToPhysical(VELOCITY), axis, index)})

    mesh = make_mesh()
    velocity_physical = flows.taylor_green_2d_physical(mesh, VISCOSITY, 0)
    cut = read(tmp_path, "cut")
    assert cut.value.shape == (2, POINTS)
    torch.testing.assert_close(cut.value, velocity_physical.select(1 + axis, index))
    assert cut.attrs == {"axis": torch.tensor(axis), "index": torch.tensor(index)}


@pytest.mark.parametrize(
    ("lower", "upper", "bins", "match"),
    [(1.0, -1.0, 4, "bound"), (1.0, 1.0, 4, "bound"), (-1.0, 1.0, 0, "bin")],
)
def test_a_histogram_with_invalid_parameters_raises(
    lower: float, upper: float, bins: int, match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        Histogram(ToPhysical(VELOCITY), lower, upper, bins)


def test_moments_below_the_first_order_raise() -> None:
    with pytest.raises(ValueError, match="order"):
        Moments(ToPhysical(VELOCITY), 0)


@pytest.mark.parametrize(
    ("axis", "index", "match"),
    [(2, 0, "axis"), (-1, 0, "axis"), (0, POINTS, "index"), (1, -1, "index")],
)
def test_a_slice_outside_the_mesh_fails_before_step_0(
    tmp_path: Path, axis: int, index: int, match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        run_at_time_0(tmp_path, {"cut": Slice(ToPhysical(VELOCITY), axis, index)})

    assert not list(tmp_path.glob("snapshot_*.h5"))


def test_the_histogram_edges_attribute_holds_the_edges_it_bins_with(
    tmp_path: Path,
) -> None:
    run_at_time_0(
        tmp_path,
        {"counts": Histogram(ToPhysical(VELOCITY), -0.3, 0.7, 3)},
        torch.float32,
    )

    edges = torch.linspace(-0.3, 0.7, 4, dtype=torch.float32)
    counts = read(tmp_path, "counts")
    assert torch.equal(counts.attrs["edges"], edges.to(torch.float64))


@dataclass(frozen=True)
class TwoRankDecomposition(SerialDecomposition):
    @property
    @override
    def world_size(self) -> int:
        return 2


def test_a_slice_refuses_a_decomposition_over_several_ranks() -> None:
    mesh = Mesh(POINTS, LENGTH, 2, TwoRankDecomposition(POINTS, 2))
    equation = Equation("momentum", "velocity", [Diffusion(mesh, "velocity", 0.1)])

    with pytest.raises(ValueError, match="serial"):
        resolve({"cut": Slice(ToPhysical(VELOCITY), 0, 0)}, [equation], mesh)


def test_the_time_and_the_constants_keep_their_float64_value_on_a_float32_mesh() -> (
    None
):
    mesh = make_mesh(torch.float32)
    equation = Equation("momentum", "velocity", [Diffusion(mesh, "velocity", 0.1)])
    plan = resolve({"time": Time(), "constant": Constant(0.1)}, [equation], mesh)
    context = Context(mesh, Shells(mesh), {}, 0.1, [equation])

    values = plan.evaluate(context)

    assert values["time"].item() == 0.1
    assert values["constant"].item() == 0.1
