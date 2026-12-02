import logging
import math
from collections.abc import Callable
from pathlib import Path

import h5py
import pytest
import torch

from specflow.catalogue import (
    Average,
    BudgetSpectral,
    Constant,
    Contribution,
    Diagnostic,
    InjectionRatePhysical,
    KineticEnergySpectral,
    PseudoDissipationPhysical,
    Spectrum,
    Variable,
)
from specflow.dealiasing import TwoThirdsDealiasing
from specflow.decomposition import SerialDecomposition
from specflow.equation import Equation
from specflow.integrators import IFRK4, FixedTimeStep
from specflow.mesh import Mesh
from specflow.outputs import Outputs, StatePlacement
from specflow.processing.statistics import window_statistic
from specflow.simulation import Simulation
from specflow.terms import Diffusion, DivergenceAdvection, OrnsteinUhlenbeckForcing

POINTS = 8
VISCOSITY = 0.05
TIME_STEP = 0.025
INTERVAL = 0.1
END = 0.4

VELOCITY = Variable("velocity")


def make_mesh() -> Mesh:
    return Mesh(POINTS, 2 * math.pi, 3, SerialDecomposition(POINTS, 3))


def initial_velocity(mesh: Mesh) -> torch.Tensor:
    generator = torch.Generator().manual_seed(0)
    shape = (mesh.dimension, *mesh.physical_shape)
    velocity_physical = torch.randn(shape, generator=generator, dtype=mesh.dtype)
    return mesh.project(mesh.decomposition.to_spectral(velocity_physical))


def make_simulation(
    path: Path,
    state: StatePlacement,
    expressions: Callable[[Contribution], dict[str, Diagnostic]] | None = None,
) -> Simulation:
    mesh = make_mesh()
    forcing = OrnsteinUhlenbeckForcing(mesh, 0.5, 0.7, 2.0, 3)
    terms = [
        Diffusion(mesh, "velocity", VISCOSITY, components=(3,)),
        DivergenceAdvection(mesh, TwoThirdsDealiasing(mesh), "velocity"),
        forcing,
    ]
    equation = Equation("momentum", "velocity", terms, projection=mesh.project)
    requests = [] if expressions is None else [expressions(Contribution(forcing))]
    outputs = Outputs(path, INTERVAL, expressions=requests, state=state)
    return Simulation(mesh, [equation], IFRK4(FixedTimeStep(TIME_STEP)), outputs)


def requested(forcing: Contribution) -> dict[str, Diagnostic]:
    return {
        "average_injection_rate": Average(InjectionRatePhysical(VELOCITY, forcing)),
        "average_pseudo_dissipation": Average(
            PseudoDissipationPhysical(VELOCITY, Constant(VISCOSITY))
        ),
        "energy_spectrum": Spectrum(KineticEnergySpectral(VELOCITY)),
        "forcing_spectrum": Spectrum(BudgetSpectral(VELOCITY, forcing)),
    }


def energy_spectrum(forcing: Contribution) -> dict[str, Diagnostic]:
    return {"energy_spectrum": Spectrum(KineticEnergySpectral(VELOCITY))}


def average_energy(forcing: Contribution) -> dict[str, Diagnostic]:
    return {"average_energy": Average(KineticEnergySpectral(VELOCITY))}


def run(
    path: Path,
    state: StatePlacement,
    expressions: Callable[[Contribution], dict[str, Diagnostic]] | None = None,
) -> None:
    simulation = make_simulation(path, state, expressions)
    simulation.run({"velocity": initial_velocity(simulation.mesh)}, END)


def evaluate_offline(path: Path, state: StatePlacement) -> None:
    simulation = make_simulation(path, state)
    outputs = simulation.outputs
    assert outputs is not None
    (equation,) = simulation.equations
    outputs.evaluate(simulation, requested(Contribution(equation.terms[-1])))


def read_group(
    path: Path, name: str
) -> dict[str, tuple[torch.Tensor, dict[str, float]]]:
    with h5py.File(path, "r") as snapshot:
        group = snapshot.get(name)
        if not isinstance(group, h5py.Group):
            return {}
        read: dict[str, tuple[torch.Tensor, dict[str, float]]] = {}
        for key in group:
            dataset = group[key]
            assert isinstance(dataset, h5py.Dataset)
            attrs = {
                str(attr): float(torch.as_tensor(dataset.attrs[attr]).item())
                for attr in dataset.attrs
            }
            read[str(key)] = (torch.as_tensor(dataset[()]), attrs)
        return read


def snapshot_paths(directory: Path) -> list[Path]:
    return sorted(directory.glob("snapshot_*.h5"))


def test_diagnostics_added_offline_equal_those_of_an_online_run(
    tmp_path: Path,
) -> None:
    run(tmp_path / "online", "every", requested)
    run(tmp_path / "offline", "every")

    evaluate_offline(tmp_path / "offline", "every")

    online_paths = snapshot_paths(tmp_path / "online")
    offline_paths = snapshot_paths(tmp_path / "offline")
    assert len(offline_paths) == len(online_paths) == 5
    for online, offline in zip(online_paths, offline_paths, strict=True):
        for name in ["diagnostics", "shells"]:
            expected = read_group(online, name)
            stored = read_group(offline, name)
            assert stored.keys() == expected.keys()
            for key, (value, attrs) in expected.items():
                torch.testing.assert_close(stored[key][0], value, rtol=1e-13, atol=0)
                assert stored[key][1] == attrs
    injection = read_group(offline_paths[-1], "diagnostics")["average_injection_rate"]
    assert injection[0].abs().item() > 0


def test_snapshots_without_the_state_are_skipped_with_a_log_line(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    run(tmp_path / "online", "final", requested)
    run(tmp_path / "offline", "final")

    with caplog.at_level(logging.INFO, logger="specflow.outputs"):
        evaluate_offline(tmp_path / "offline", "final")

    *skipped, final = snapshot_paths(tmp_path / "offline")
    assert len(skipped) == 4
    for path in skipped:
        assert read_group(path, "diagnostics") == {}
        assert any(
            path.name in record.getMessage() and "skip" in record.getMessage()
            for record in caplog.records
        )
    expected = read_group(snapshot_paths(tmp_path / "online")[-1], "diagnostics")
    stored = read_group(final, "diagnostics")
    assert stored.keys() == expected.keys()
    for key, (value, _) in expected.items():
        torch.testing.assert_close(stored[key][0], value, rtol=1e-13, atol=0)


def test_a_run_resumes_after_diagnostics_were_added_offline(tmp_path: Path) -> None:
    run(tmp_path, "final", average_energy)
    evaluate_offline(tmp_path, "final")

    make_simulation(tmp_path, "final", average_energy).resume(END + 2 * INTERVAL)

    paths = snapshot_paths(tmp_path)
    assert len(paths) == round(END / INTERVAL) + 3
    assert list(read_group(paths[-1], "diagnostics")) == ["average_energy"]


def test_a_requested_name_already_stored_raises_before_any_file_is_modified(
    tmp_path: Path,
) -> None:
    path = tmp_path / "run"
    run(path, "every", energy_spectrum)
    paths = snapshot_paths(path)
    before = [file.read_bytes() for file in paths]

    with pytest.raises(ValueError, match="energy_spectrum"):
        evaluate_offline(path, "every")

    assert [file.read_bytes() for file in paths] == before


def test_the_window_statistic_reads_diagnostics_added_offline_like_online_ones(
    tmp_path: Path,
) -> None:
    run(tmp_path / "online", "every", requested)
    run(tmp_path / "offline", "every")
    evaluate_offline(tmp_path / "offline", "every")
    names = ["average_injection_rate", "energy_spectrum"]

    for name in ["online", "offline"]:
        window_statistic(
            tmp_path / name,
            tmp_path / f"{name}.h5",
            0,
            END,
            block_length=2,
            names=names,
        )

    with (
        h5py.File(tmp_path / "online.h5", "r") as online,
        h5py.File(tmp_path / "offline.h5", "r") as offline,
    ):
        for statistic in ["mean", "standard_error"]:
            for name in names:
                expected = online[f"{statistic}/{name}"]
                stored = offline[f"{statistic}/{name}"]
                assert isinstance(expected, h5py.Dataset)
                assert isinstance(stored, h5py.Dataset)
                torch.testing.assert_close(
                    torch.as_tensor(stored[()]),
                    torch.as_tensor(expected[()]),
                    rtol=1e-12,
                    atol=0,
                )
