import math
import subprocess
from collections.abc import Iterable
from pathlib import Path

import h5py
import pytest
import torch

from specflow import flows
from specflow.decomposition import SerialDecomposition
from specflow.equation import Equation
from specflow.integrators import IFRK4, FixedTimeStep
from specflow.mesh import Mesh
from specflow.outputs import TIME_SERIES_NAME, Outputs, snapshots
from specflow.processing.diagnostics import dissipation_rate, kinetic_energy
from specflow.processing.evaluation import Request
from specflow.processing.spectra import Shells, energy_spectrum
from specflow.processing.statistics import Source, window_statistic
from specflow.simulation import Simulation
from specflow.terms import Diffusion

POINTS = 16
LENGTH = 2 * math.pi
VISCOSITY = 0.5
AMPLITUDES = {1: 1.0, 2: -0.5, 3: 0.25}
TIME_STEP = 0.1
INTERVAL = 0.25
STEPS_PER_INTERVAL = 3
COMPONENTS = 4096
NAMES = ("energy", "spectrum", "dissipation")
ENERGY_REQUESTS: dict[str, Request] = {
    "energy": kinetic_energy,
    "spectrum": energy_spectrum,
    "dissipation": dissipation_rate,
}

each_source = pytest.mark.parametrize("source", list(Source))


def make_mesh() -> Mesh:
    return Mesh(POINTS, LENGTH, 1, SerialDecomposition(POINTS, 1))


def exact_spectral(mesh: Mesh, time: float) -> torch.Tensor:
    solution_physical = flows.diffusion_1d_physical(mesh, AMPLITUDES, VISCOSITY, time)
    return mesh.decomposition.to_spectral(solution_physical.unsqueeze(0))


def exact_energy(time: float) -> float:
    return sum(
        0.25 * amplitude**2 * math.exp(-2 * VISCOSITY * integer**2 * time)
        for integer, amplitude in AMPLITUDES.items()
    )


def exact_dissipation(time: float) -> float:
    return sum(
        0.5
        * VISCOSITY
        * (integer * amplitude) ** 2
        * math.exp(-2 * VISCOSITY * integer**2 * time)
        for integer, amplitude in AMPLITUDES.items()
    )


def exact_spectrum(time: float) -> torch.Tensor:
    spectrum = torch.zeros(POINTS // 2 + 1, dtype=torch.float64)
    for integer, amplitude in AMPLITUDES.items():
        spectrum[integer] = (
            0.25 * amplitude**2 * math.exp(-2 * VISCOSITY * integer**2 * time)
        )
    return spectrum


def run(
    mesh: Mesh,
    directory: Path,
    end: float,
    requests: dict[str, Request] | None = None,
    requests_interval: int = STEPS_PER_INTERVAL,
) -> None:
    equation = Equation(
        "momentum",
        "velocity",
        [Diffusion(mesh, "velocity", VISCOSITY, components=(1,))],
    )
    constants = {"mesh": mesh, "viscosity": VISCOSITY, "shells": Shells(mesh)}
    outputs = Outputs(directory, INTERVAL, requests, requests_interval, constants)
    simulation = Simulation(mesh, [equation], IFRK4(FixedTimeStep(TIME_STEP)), outputs)
    simulation.run({"velocity": exact_spectral(mesh, 0)}, end)


def write_energies(
    directory: Path, mesh: Mesh, indices: Iterable[int] | None = None
) -> None:
    shells = Shells(mesh)
    for snapshot in snapshots(directory, mesh, indices):
        velocity_spectral = snapshot.state["velocity"]
        snapshot.write("energy", kinetic_energy(mesh, velocity_spectral))
        snapshot.write("spectrum", energy_spectrum(shells, velocity_spectral))
        snapshot.write(
            "dissipation", dissipation_rate(mesh, velocity_spectral, VISCOSITY)
        )


def write_noise(directory: Path, mesh: Mesh) -> None:
    generator = torch.Generator().manual_seed(0)
    for snapshot in snapshots(directory, mesh):
        snapshot.write(
            "noise", torch.randn(COMPONENTS, generator=generator, dtype=torch.float64)
        )


def energies_run(directory: Path, source: Source, end: float = 1) -> None:
    mesh = make_mesh()
    if source is Source.TIME_SERIES:
        run(mesh, directory, end, ENERGY_REQUESTS)
        return
    run(mesh, directory, end)
    write_energies(directory, mesh)


def noise_run(directory: Path, end: float) -> None:
    mesh = make_mesh()
    run(mesh, directory, end)
    write_noise(directory, mesh)


def read_dataset(file: h5py.File, name: str) -> torch.Tensor:
    dataset = file[name]
    assert isinstance(dataset, h5py.Dataset)
    return torch.as_tensor(dataset[()])


def group_names(file: h5py.File, name: str) -> list[str]:
    group = file[name]
    assert isinstance(group, h5py.Group)
    return sorted(str(key) for key in group)


def read_time_series(directory: Path) -> dict[str, torch.Tensor]:
    with h5py.File(directory / TIME_SERIES_NAME, "r") as series:
        return {
            name: read_dataset(series, name)
            for name in map(str, series)
            if name != "commit"
        }


def read_diagnostic(directory: Path, name: str) -> tuple[list[float], torch.Tensor]:
    times: list[float] = []
    values: list[torch.Tensor] = []
    for path in sorted(directory.glob("snapshot_*.h5")):
        with h5py.File(path, "r") as snapshot:
            times.append(float(torch.as_tensor(snapshot.attrs["time"]).item()))
            values.append(read_dataset(snapshot, f"diagnostics/{name}"))
    return times, torch.stack(values)


def read_file(path: Path) -> tuple[dict[str, object], dict[str, torch.Tensor]]:
    with h5py.File(path, "r") as file:
        names: list[str] = []
        file.visit(names.append)
        datasets = {
            name: read_dataset(file, name)
            for name in names
            if isinstance(file[name], h5py.Dataset)
        }
        return dict(file.attrs), datasets


def block_standard_error(samples: torch.Tensor, block_length: int) -> torch.Tensor:
    blocks = samples.shape[0] // block_length
    used = samples[: blocks * block_length]
    means = used.reshape(blocks, block_length, *samples.shape[1:]).mean(dim=1)
    return means.std(dim=0, correction=1) / math.sqrt(blocks)


def test_the_time_series_and_snapshots_holding_the_same_samples_give_one_statistic(
    tmp_path: Path,
) -> None:
    mesh = make_mesh()
    run(mesh, tmp_path / "run", 1, ENERGY_REQUESTS)
    write_energies(tmp_path / "run", mesh)
    from_series = tmp_path / "from_series.h5"
    from_snapshots = tmp_path / "from_snapshots.h5"

    window_statistic(
        tmp_path / "run", Source.TIME_SERIES, from_series, NAMES, 0.25, 1, 2
    )
    window_statistic(
        tmp_path / "run", Source.SNAPSHOTS, from_snapshots, NAMES, 0.25, 1, 2
    )

    series_attrs, series_datasets = read_file(from_series)
    snapshot_attrs, snapshot_datasets = read_file(from_snapshots)
    assert series_attrs == snapshot_attrs
    assert series_attrs["samples"] == 4
    expected = [
        f"{kind}/{name}" for kind in ("mean", "standard_error") for name in NAMES
    ]
    assert sorted(series_datasets) == sorted(snapshot_datasets) == sorted(expected)
    for name, values in series_datasets.items():
        assert torch.equal(values, snapshot_datasets[name])


@each_source
def test_the_window_means_of_diagnostics_match_their_analytic_values(
    tmp_path: Path, source: Source
) -> None:
    energies_run(tmp_path / "run", source)
    statistic = tmp_path / "time_statistics.h5"

    window_statistic(
        tmp_path / "run", source, statistic, NAMES, 0.25, 1, block_length=2
    )

    times = [0.25, 0.5, 0.75, 1.0]
    expected = torch.stack([exact_spectrum(time) for time in times]).mean(dim=0)
    exact = torch.tensor([exact_energy(time) for time in times], dtype=torch.float64)
    with h5py.File(statistic, "r") as average:
        spectrum = read_dataset(average, "mean/spectrum")
        spectrum_error = read_dataset(average, "standard_error/spectrum")
        dissipation = read_dataset(average, "mean/dissipation")
        dissipation_error = read_dataset(average, "standard_error/dissipation")
        energy = read_dataset(average, "mean/energy")
        energy_error = read_dataset(average, "standard_error/energy")
    torch.testing.assert_close(spectrum, expected, rtol=0, atol=1e-14)
    assert spectrum_error.shape == expected.shape
    assert dissipation.item() == pytest.approx(
        sum(exact_dissipation(time) for time in times) / len(times), rel=1e-12
    )
    assert dissipation_error.shape == ()
    assert energy.item() == pytest.approx(exact.mean().item(), rel=1e-12)
    assert energy_error.item() == pytest.approx(
        block_standard_error(exact, 2).item(), rel=1e-10
    )


def test_every_row_of_the_time_series_in_the_window_is_a_sample(
    tmp_path: Path,
) -> None:
    run(make_mesh(), tmp_path / "run", 1, ENERGY_REQUESTS, requests_interval=1)
    statistic = tmp_path / "time_statistics.h5"

    window_statistic(
        tmp_path / "run", Source.TIME_SERIES, statistic, ["energy"], 0.25, 1, 3
    )

    times: list[float] = read_time_series(tmp_path / "run")["time"].tolist()
    inside = [time for time in times if 0.25 <= time <= 1]
    exact = torch.tensor([exact_energy(time) for time in inside], dtype=torch.float64)
    with h5py.File(statistic, "r") as average:
        samples = average.attrs["samples"]
        energy = read_dataset(average, "mean/energy")
        energy_error = read_dataset(average, "standard_error/energy")
    assert len(times) == 13
    assert samples == len(inside) == 10
    assert energy.item() == pytest.approx(exact.mean().item(), rel=1e-12)
    assert energy_error.item() == pytest.approx(
        block_standard_error(exact, 3).item(), rel=1e-10
    )


def test_a_trailing_partial_block_is_left_out_of_the_standard_error_only(
    tmp_path: Path,
) -> None:
    noise_run(tmp_path / "run", 2.25)
    statistic = tmp_path / "time_statistics.h5"

    window_statistic(
        tmp_path / "run", Source.SNAPSHOTS, statistic, ["noise"], 0, 2.25, 3
    )

    times, samples = read_diagnostic(tmp_path / "run", "noise")
    assert len(times) == 10
    with h5py.File(statistic, "r") as average:
        mean = read_dataset(average, "mean/noise")
        standard_error = read_dataset(average, "standard_error/noise")
    torch.testing.assert_close(mean, samples.mean(dim=0), rtol=1e-14, atol=0)
    torch.testing.assert_close(
        standard_error, block_standard_error(samples, 3), rtol=1e-14, atol=0
    )


def test_the_standard_error_of_independent_samples_matches_their_variance(
    tmp_path: Path,
) -> None:
    noise_run(tmp_path / "run", 2)
    statistic = tmp_path / "time_statistics.h5"

    window_statistic(
        tmp_path / "run", Source.SNAPSHOTS, statistic, ["noise"], 0.25, 2, 2
    )

    with h5py.File(statistic, "r") as average:
        standard_error = read_dataset(average, "standard_error/noise")
    samples = 8
    assert standard_error.square().mean().item() == pytest.approx(1 / samples, rel=0.05)


def test_integer_diagnostics_are_averaged_in_float64(tmp_path: Path) -> None:
    mesh = make_mesh()
    run(mesh, tmp_path / "run", 1)
    for snapshot in snapshots(tmp_path / "run", mesh):
        snapshot.write("counts", torch.tensor([snapshot.step, 1], dtype=torch.int64))
    statistic = tmp_path / "time_statistics.h5"

    window_statistic(tmp_path / "run", Source.SNAPSHOTS, statistic, ["counts"], 0, 1, 2)

    with h5py.File(statistic, "r") as average:
        mean = read_dataset(average, "mean/counts")
    assert mean.dtype == torch.float64
    torch.testing.assert_close(
        mean, torch.tensor([6.0, 1.0], dtype=torch.float64), rtol=0, atol=0
    )


@each_source
def test_the_time_statistics_file_holds_the_chosen_names_its_window_and_mesh(
    tmp_path: Path, source: Source
) -> None:
    energies_run(tmp_path / "run", source)
    statistic = tmp_path / "time_statistics.h5"
    head = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=Path(__file__).parent,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()

    window_statistic(
        tmp_path / "run", source, statistic, ["spectrum", "energy"], 0.25, 1, 2
    )

    with h5py.File(statistic, "r") as average:
        assert sorted(average) == ["mean", "standard_error"]
        assert group_names(average, "mean") == ["energy", "spectrum"]
        assert group_names(average, "standard_error") == ["energy", "spectrum"]
        assert dict(average.attrs) == {
            "start": 0.25,
            "end": 1.0,
            "samples": 4,
            "block_length": 2,
            "points": POINTS,
            "length": LENGTH,
            "dimension": 1,
            "dtype": "float64",
            "commit": head,
        }


def test_a_name_missing_outside_the_window_is_not_needed(tmp_path: Path) -> None:
    mesh = make_mesh()
    run(mesh, tmp_path / "run", 1)
    write_energies(tmp_path / "run", mesh, indices=[1, 2, 3, 4])
    statistic = tmp_path / "time_statistics.h5"

    window_statistic(tmp_path / "run", Source.SNAPSHOTS, statistic, NAMES, 0.25, 1, 2)

    with h5py.File(statistic, "r") as average:
        assert group_names(average, "mean") == sorted(NAMES)


@each_source
def test_the_statistic_refuses_to_overwrite_a_file(
    tmp_path: Path, source: Source
) -> None:
    energies_run(tmp_path / "run", source)
    statistic = tmp_path / "time_statistics.h5"
    statistic.write_bytes(b"earlier window")

    with pytest.raises(FileExistsError):
        window_statistic(tmp_path / "run", source, statistic, NAMES, 0.25, 1, 2)

    assert statistic.read_bytes() == b"earlier window"


@each_source
@pytest.mark.parametrize("unknown", ["enstrophy", "time", "step", "commit"])
def test_an_unknown_name_raises(tmp_path: Path, source: Source, unknown: str) -> None:
    energies_run(tmp_path / "run", source)
    statistic = tmp_path / "time_statistics.h5"

    with pytest.raises(ValueError, match=unknown):
        window_statistic(
            tmp_path / "run", source, statistic, ["energy", unknown], 0, 1, 2
        )

    assert not statistic.exists()


def test_a_name_missing_from_one_snapshot_of_the_window_raises(
    tmp_path: Path,
) -> None:
    mesh = make_mesh()
    run(mesh, tmp_path / "run", 1)
    write_energies(tmp_path / "run", mesh, indices=[0, 1, 3, 4])
    statistic = tmp_path / "time_statistics.h5"

    with pytest.raises(ValueError, match=r"snapshot_000002\.h5.*'energy'"):
        window_statistic(tmp_path / "run", Source.SNAPSHOTS, statistic, NAMES, 0, 1, 2)

    assert not statistic.exists()


@each_source
def test_no_name_raises(tmp_path: Path, source: Source) -> None:
    energies_run(tmp_path / "run", source)
    statistic = tmp_path / "time_statistics.h5"

    with pytest.raises(ValueError, match="no name"):
        window_statistic(tmp_path / "run", source, statistic, [], 0, 1, 2)

    assert not statistic.exists()


@each_source
@pytest.mark.parametrize(
    ("start", "end", "block_length"), [(0.25, 1, 3), (0.5, 1, 2), (2, 3, 1)]
)
def test_fewer_than_two_blocks_raise(
    tmp_path: Path, source: Source, start: float, end: float, block_length: int
) -> None:
    energies_run(tmp_path / "run", source)
    statistic = tmp_path / "time_statistics.h5"

    with pytest.raises(ValueError, match="two blocks"):
        window_statistic(
            tmp_path / "run", source, statistic, NAMES, start, end, block_length
        )

    assert not statistic.exists()


@each_source
def test_a_block_length_below_one_raises(tmp_path: Path, source: Source) -> None:
    energies_run(tmp_path / "run", source)
    statistic = tmp_path / "time_statistics.h5"

    with pytest.raises(ValueError, match="block length"):
        window_statistic(tmp_path / "run", source, statistic, NAMES, 0, 1, 0)

    assert not statistic.exists()


@each_source
def test_a_window_without_a_sample_raises(tmp_path: Path, source: Source) -> None:
    energies_run(tmp_path / "run", source)
    statistic = tmp_path / "time_statistics.h5"

    with pytest.raises(ValueError, match="0 samples"):
        window_statistic(tmp_path / "run", source, statistic, NAMES, 0.26, 0.49, 1)

    assert not statistic.exists()


@each_source
def test_a_directory_without_a_snapshot_raises(tmp_path: Path, source: Source) -> None:
    (tmp_path / "run").mkdir()
    statistic = tmp_path / "time_statistics.h5"

    with pytest.raises(FileNotFoundError):
        window_statistic(tmp_path / "run", source, statistic, NAMES, 0, 1, 1)

    assert not statistic.exists()


def test_a_run_without_a_time_series_raises(tmp_path: Path) -> None:
    energies_run(tmp_path / "run", Source.SNAPSHOTS)
    statistic = tmp_path / "time_statistics.h5"

    with pytest.raises(FileNotFoundError, match="time_series"):
        window_statistic(
            tmp_path / "run", Source.TIME_SERIES, statistic, NAMES, 0, 1, 2
        )

    assert not statistic.exists()


def test_a_diagnostic_of_other_shapes_across_the_window_raises(
    tmp_path: Path,
) -> None:
    mesh = make_mesh()
    run(mesh, tmp_path / "run", 1)
    for snapshot in snapshots(tmp_path / "run", mesh):
        snapshot.write("growing", torch.zeros(snapshot.step + 1, dtype=torch.float64))
    statistic = tmp_path / "time_statistics.h5"

    with pytest.raises(ValueError, match="growing"):
        window_statistic(
            tmp_path / "run", Source.SNAPSHOTS, statistic, ["growing"], 0, 1, 1
        )

    assert not statistic.exists()
