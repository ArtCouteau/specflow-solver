import logging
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
    Average,
    Constant,
    Context,
    Contribution,
    Diagnostic,
    Field,
    KineticEnergyPhysical,
    KineticEnergySpectral,
    Scalar,
    Spectral,
    Time,
    ToPhysical,
    ToSpectral,
    Variable,
)
from specflow.decomposition import SerialDecomposition
from specflow.equation import Equation
from specflow.integrators import IFRK4, FixedTimeStep
from specflow.mesh import Mesh
from specflow.outputs import Outputs
from specflow.simulation import Simulation
from specflow.terms import Diffusion, State

POINTS = 16
LENGTH = 2 * math.pi
VISCOSITY = 0.5
AMPLITUDE = 0.75
TIME_STEP = 0.05
INTERVAL = 0.25
END = 0.5

VELOCITY = Variable("velocity")


def make_mesh() -> Mesh:
    return Mesh(POINTS, LENGTH, 1, SerialDecomposition(POINTS, 1))


def single_mode(mesh: Mesh) -> torch.Tensor:
    velocity_physical = flows.diffusion_1d_physical(mesh, {1: AMPLITUDE}, VISCOSITY, 0)
    return mesh.decomposition.to_spectral(velocity_physical.unsqueeze(0))


def exact_energy(time: float) -> float:
    return 0.25 * AMPLITUDE**2 * math.exp(-2 * VISCOSITY * time)


def make_simulation(
    mesh: Mesh, outputs: Outputs, diffusion: Diffusion | None = None
) -> Simulation:
    term = diffusion or Diffusion(mesh, "velocity", VISCOSITY, components=(1,))
    equation = Equation("momentum", "velocity", [term])
    return Simulation(mesh, [equation], IFRK4(FixedTimeStep(TIME_STEP)), outputs)


def run(
    path: Path,
    *expressions: dict[str, Diagnostic],
    diffusion: Diffusion | None = None,
) -> None:
    mesh = make_mesh()
    outputs = Outputs(path, INTERVAL, expressions=expressions)
    simulation = make_simulation(mesh, outputs, diffusion)
    simulation.run({"velocity": single_mode(mesh)}, END)


@dataclass(frozen=True)
class Written:
    value: float
    attrs: dict[str, float]


def number(value: object) -> float:
    return float(torch.as_tensor(value).item())


def read_diagnostics(path: Path) -> list[tuple[float, dict[str, Written]]]:
    snapshots: list[tuple[float, dict[str, Written]]] = []
    for snapshot_path in sorted(path.glob("snapshot_*.h5")):
        with h5py.File(snapshot_path, "r") as snapshot:
            group = snapshot["diagnostics"]
            assert isinstance(group, h5py.Group)
            written: dict[str, Written] = {}
            for name in group:
                dataset = group[name]
                assert isinstance(dataset, h5py.Dataset)
                attrs = {str(key): number(dataset.attrs[key]) for key in dataset.attrs}
                written[str(name)] = Written(number(dataset[()]), attrs)
            snapshots.append((number(snapshot.attrs["time"]), written))
    return snapshots


def values(path: Path, name: str) -> list[tuple[float, float]]:
    return [(time, written[name].value) for time, written in read_diagnostics(path)]


@dataclass
class Counter:
    calls: int = 0


@dataclass(frozen=True)
class Counted(Field[Spectral]):
    counted: Field[Spectral]
    counter: Counter = field(compare=False, hash=False)

    @property
    @override
    def space(self) -> type[Spectral]:
        return Spectral

    @property
    @override
    def inputs(self) -> tuple[Diagnostic, ...]:
        return (self.counted,)

    @override
    def compute(self, inputs: Sequence[torch.Tensor], context: Context) -> torch.Tensor:
        self.counter.calls += 1
        return inputs[0].clone()


@dataclass(frozen=True)
class Shifted(Scalar):
    value: Scalar
    shift: Constant

    @property
    @override
    def inputs(self) -> tuple[Diagnostic, ...]:
        return (self.value, self.shift)

    @override
    def compute(self, inputs: Sequence[torch.Tensor], context: Context) -> torch.Tensor:
        return inputs[0] + inputs[1]


@dataclass(frozen=True)
class ExactEnergy(Scalar):
    time: Time = Time()

    @property
    @override
    def inputs(self) -> tuple[Diagnostic, ...]:
        return (self.time,)

    @override
    def compute(self, inputs: Sequence[torch.Tensor], context: Context) -> torch.Tensor:
        return inputs[0].mul(-2 * VISCOSITY).exp_().mul_(0.25 * AMPLITUDE**2)


def test_the_average_kinetic_energy_of_one_mode_is_in_every_snapshot(
    tmp_path: Path,
) -> None:
    run(tmp_path, {"kinetic_energy": Average(KineticEnergyPhysical(VELOCITY))})

    written = values(tmp_path, "kinetic_energy")
    assert [time for time, _ in written] == [0.0, 0.25, 0.5]
    for time, value in written:
        assert value == pytest.approx(exact_energy(time), rel=1e-12)


def test_the_two_paths_to_the_average_kinetic_energy_agree(tmp_path: Path) -> None:
    run(
        tmp_path,
        {
            "at_points": Average(KineticEnergyPhysical(VELOCITY)),
            "per_mode": Average(KineticEnergySpectral(VELOCITY)),
            "transformed": Average(
                KineticEnergyPhysical(ToSpectral(ToPhysical(VELOCITY)))
            ),
        },
    )

    for _, written in read_diagnostics(tmp_path):
        at_points = written["at_points"].value
        assert written["per_mode"].value == pytest.approx(at_points, rel=1e-12)
        assert written["transformed"].value == pytest.approx(at_points, rel=1e-12)


def test_a_field_requested_through_two_diagnostics_is_computed_once_per_output_time(
    tmp_path: Path,
) -> None:
    counter = Counter()
    run(
        tmp_path,
        {"energy": Average(KineticEnergySpectral(Counted(VELOCITY, counter)))},
        {"mean": Average(ToPhysical(Counted(VELOCITY, counter)))},
    )

    assert counter.calls == 3


def test_a_contribution_is_the_projected_tendency_of_its_term(tmp_path: Path) -> None:
    mesh = make_mesh()
    diffusion = Diffusion(mesh, "velocity", VISCOSITY, components=(1,))

    run(
        tmp_path,
        {"rate": Average(KineticEnergySpectral(Contribution(diffusion)))},
        diffusion=diffusion,
    )

    for time, value in values(tmp_path, "rate"):
        assert value == pytest.approx(VISCOSITY**2 * exact_energy(time), rel=1e-12)


def test_the_plan_is_logged_once_when_the_run_starts(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.INFO, logger="specflow"):
        run(tmp_path, {"kinetic_energy": Average(KineticEnergyPhysical(VELOCITY))})

    plans = [r.getMessage() for r in caplog.records if "plan" in r.getMessage()]
    assert len(plans) == 1
    assert "kinetic_energy" in plans[0]
    assert caplog.records[0].getMessage() == plans[0]


def test_a_contribution_of_a_term_absent_from_the_equations_fails_before_step_0(
    tmp_path: Path,
) -> None:
    absent = Diffusion(make_mesh(), "velocity", VISCOSITY, components=(1,))

    with pytest.raises(ValueError, match="diffusion"):
        run(tmp_path, {"rate": Average(KineticEnergySpectral(Contribution(absent)))})

    assert not list(tmp_path.glob("snapshot_*.h5"))


def test_a_variable_absent_from_the_state_fails_before_step_0(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="scalar"):
        run(tmp_path, {"variance": Average(KineticEnergySpectral(Variable("scalar")))})

    assert not list(tmp_path.glob("snapshot_*.h5"))


def test_a_name_used_in_two_mappings_fails_at_construction(tmp_path: Path) -> None:
    energy = Average(KineticEnergyPhysical(VELOCITY))

    with pytest.raises(ValueError, match="energy"):
        Outputs(
            tmp_path, INTERVAL, expressions=[{"energy": energy}, {"energy": energy}]
        )


def velocity_of(state: State, time: float) -> torch.Tensor:
    return state["velocity"]


def test_a_name_used_by_a_sampled_diagnostic_fails_at_construction(
    tmp_path: Path,
) -> None:
    energy = Average(KineticEnergyPhysical(VELOCITY))

    with pytest.raises(ValueError, match="energy"):
        Outputs(
            tmp_path,
            INTERVAL,
            sampled={"energy": velocity_of},
            expressions=[{"energy": energy}],
        )


def test_a_constant_used_by_a_diagnostic_is_an_attribute_of_its_dataset(
    tmp_path: Path,
) -> None:
    energy = Average(KineticEnergyPhysical(VELOCITY))

    run(tmp_path, {"shifted": Shifted(energy, Constant(2.0)), "energy": energy})

    for time, written in read_diagnostics(tmp_path):
        assert written["shifted"].value == pytest.approx(exact_energy(time) + 2.0)
        assert written["shifted"].attrs == {"shift": 2.0}
        assert written["energy"].attrs == {}


def test_two_constants_of_one_name_with_different_values_fail_at_construction(
    tmp_path: Path,
) -> None:
    energy = Average(KineticEnergyPhysical(VELOCITY))
    twice = Shifted(Shifted(energy, Constant(1.0)), Constant(2.0))

    with pytest.raises(ValueError, match="shift"):
        Outputs(tmp_path, INTERVAL, expressions=[{"twice": twice}])


def test_a_case_defined_diagnostic_reading_the_time_gets_the_output_time(
    tmp_path: Path,
) -> None:
    run(
        tmp_path,
        {"exact": ExactEnergy(), "energy": Average(KineticEnergyPhysical(VELOCITY))},
    )

    for _, written in read_diagnostics(tmp_path):
        exact = written["exact"].value
        assert written["energy"].value == pytest.approx(exact, rel=1e-12)


def test_a_non_finite_diagnostic_raises_with_its_name_step_and_time(
    tmp_path: Path,
) -> None:
    energy = Average(KineticEnergyPhysical(VELOCITY))

    with pytest.raises(FloatingPointError, match=r"'broken'.*step 0, time 0"):
        run(tmp_path, {"broken": Shifted(energy, Constant(math.nan))})

    assert not list(tmp_path.glob("snapshot_*.h5"))


def test_a_resumed_run_keeps_its_catalogue_diagnostics(tmp_path: Path) -> None:
    mesh = make_mesh()
    expressions = [{"energy": Average(KineticEnergyPhysical(VELOCITY))}]
    outputs = Outputs(tmp_path, INTERVAL, expressions=expressions)
    make_simulation(mesh, outputs).run({"velocity": single_mode(mesh)}, INTERVAL)

    make_simulation(mesh, outputs).resume(END)

    written = values(tmp_path, "energy")
    assert [time for time, _ in written] == [0.0, 0.25, 0.5]
    for time, value in written:
        assert value == pytest.approx(exact_energy(time), rel=1e-12)
