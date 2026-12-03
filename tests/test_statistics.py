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
from specflow.outputs import Outputs, snapshots
from specflow.processing import diagnostics, spectra
from specflow.processing.spectra import Shells
from specflow.processing.statistics import window_statistic
from specflow.simulation import Simulation
from specflow.terms import Diffusion

POINTS = 16
LENGTH = 2 * math.pi
VISCOSITY = 0.5
AMPLITUDES = {1: 1.0, 2: -0.5, 3: 0.25}
TIME_STEP = 0.1
INTERVAL = 0.25
COMPONENTS = 4096
NAMES = ("energy", "spectrum", "dissipation")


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


def run(mesh: Mesh, directory: Path, end: float) -> None:
    equation = Equation(
        "momentum",
        "velocity",
        [Diffusion(mesh, "velocity", VISCOSITY, components=(1,))],
    )
    outputs = Outputs(directory, INTERVAL)
    simulation = Simulation(mesh, [equation], IFRK4(FixedTimeStep(TIME_STEP)), outputs)
    simulation.run({"velocity": exact_spectral(mesh, 0)}, end)


def write_energies(
    directory: Path, mesh: Mesh, indices: Iterable[int] | None = None
) -> None:
    shells = Shells(mesh)
    for snapshot in snapshots(directory, mesh, indices):
        velocity_spectral = snapshot.state["velocity"]
        snapshot.write("energy", diagnostics.kinetic_energy(mesh, velocity_spectral))
        snapshot.write("spectrum", spectra.energy_spectrum(shells, velocity_spectral))
        snapshot.write(
            "dissipation",
            diagnostics.dissipation_rate(mesh, velocity_spectral, VISCOSITY),
        )


def write_noise(directory: Path, mesh: Mesh) -> None:
    generator = torch.Generator().manual_seed(0)
    for snapshot in snapshots(directory, mesh):
        snapshot.write(
            "noise", torch.randn(COMPONENTS, generator=generator, dtype=torch.float64)
        )


def energies_run(directory: Path, end: float = 1) -> None:
    mesh = make_mesh()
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


def read_diagnostic(directory: Path, name: str) -> tuple[list[float], torch.Tensor]:
    times: list[float] = []
    values: list[torch.Tensor] = []
    for path in sorted(directory.glob("snapshot_*.h5")):
        with h5py.File(path, "r") as snapshot:
            times.append(float(torch.as_tensor(snapshot.attrs["time"]).item()))
            values.append(read_dataset(snapshot, f"diagnostics/{name}"))
    return times, torch.stack(values)


def block_standard_error(samples: torch.Tensor, block_length: int) -> torch.Tensor:
    blocks = samples.shape[0] // block_length
    used = samples[: blocks * block_length]
    means = used.reshape(blocks, block_length, *samples.shape[1:]).mean(dim=1)
    return means.std(dim=0, correction=1) / math.sqrt(blocks)


def test_the_window_means_of_diagnostics_match_their_analytic_values(
    tmp_path: Path,
) -> None:
    energies_run(tmp_path / "run")
    statistic = tmp_path / "time_statistics.h5"

    window_statistic(tmp_path / "run", statistic, NAMES, 0.25, 1, block_length=2)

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


def test_a_trailing_partial_block_is_left_out_of_the_standard_error_only(
    tmp_path: Path,
) -> None:
    noise_run(tmp_path / "run", 2.25)
    statistic = tmp_path / "time_statistics.h5"

    window_statistic(tmp_path / "run", statistic, ["noise"], 0, 2.25, block_length=3)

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

    window_statistic(tmp_path / "run", statistic, ["noise"], 0.25, 2, block_length=2)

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

    window_statistic(tmp_path / "run", statistic, ["counts"], 0, 1, block_length=2)

    with h5py.File(statistic, "r") as average:
        mean = read_dataset(average, "mean/counts")
    assert mean.dtype == torch.float64
    torch.testing.assert_close(
        mean, torch.tensor([6.0, 1.0], dtype=torch.float64), rtol=0, atol=0
    )


def test_the_time_statistics_file_holds_the_chosen_names_its_window_and_mesh(
    tmp_path: Path,
) -> None:
    energies_run(tmp_path / "run")
    statistic = tmp_path / "time_statistics.h5"
    head = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=Path(__file__).parent,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()

    window_statistic(
        tmp_path / "run", statistic, ["spectrum", "energy"], 0.25, 1, block_length=2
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

    window_statistic(tmp_path / "run", statistic, NAMES, 0.25, 1, block_length=2)

    with h5py.File(statistic, "r") as average:
        assert group_names(average, "mean") == sorted(NAMES)


def test_the_statistic_refuses_to_overwrite_a_file(tmp_path: Path) -> None:
    energies_run(tmp_path / "run")
    statistic = tmp_path / "time_statistics.h5"
    statistic.write_bytes(b"earlier window")

    with pytest.raises(FileExistsError):
        window_statistic(tmp_path / "run", statistic, NAMES, 0.25, 1, block_length=2)

    assert statistic.read_bytes() == b"earlier window"


def test_a_name_no_snapshot_holds_raises(tmp_path: Path) -> None:
    energies_run(tmp_path / "run")
    statistic = tmp_path / "time_statistics.h5"

    with pytest.raises(ValueError, match="enstrophy"):
        window_statistic(
            tmp_path / "run", statistic, ["energy", "enstrophy"], 0, 1, block_length=2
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
        window_statistic(tmp_path / "run", statistic, NAMES, 0, 1, block_length=2)

    assert not statistic.exists()


def test_no_name_raises(tmp_path: Path) -> None:
    energies_run(tmp_path / "run")
    statistic = tmp_path / "time_statistics.h5"

    with pytest.raises(ValueError, match="no name"):
        window_statistic(tmp_path / "run", statistic, [], 0, 1, block_length=2)

    assert not statistic.exists()


@pytest.mark.parametrize(
    ("start", "end", "block_length"), [(0.25, 1, 3), (0.5, 1, 2), (2, 3, 1)]
)
def test_fewer_than_two_blocks_raise(
    tmp_path: Path, start: float, end: float, block_length: int
) -> None:
    energies_run(tmp_path / "run")
    statistic = tmp_path / "time_statistics.h5"

    with pytest.raises(ValueError, match="two blocks"):
        window_statistic(tmp_path / "run", statistic, NAMES, start, end, block_length)

    assert not statistic.exists()


def test_a_block_length_below_one_raises(tmp_path: Path) -> None:
    energies_run(tmp_path / "run")

    with pytest.raises(ValueError, match="block length"):
        window_statistic(tmp_path / "run", tmp_path / "average.h5", NAMES, 0, 1, 0)


def test_a_window_without_a_snapshot_raises(tmp_path: Path) -> None:
    energies_run(tmp_path / "run")
    statistic = tmp_path / "time_statistics.h5"

    with pytest.raises(ValueError, match="0 samples"):
        window_statistic(tmp_path / "run", statistic, NAMES, 0.26, 0.49, 1)

    assert not statistic.exists()


def test_a_directory_without_a_snapshot_raises(tmp_path: Path) -> None:
    (tmp_path / "run").mkdir()

    with pytest.raises(FileNotFoundError):
        window_statistic(
            tmp_path / "run", tmp_path / "average.h5", NAMES, 0, 1, block_length=1
        )


def test_a_diagnostic_of_other_shapes_across_the_window_raises(
    tmp_path: Path,
) -> None:
    mesh = make_mesh()
    run(mesh, tmp_path / "run", 1)
    for snapshot in snapshots(tmp_path / "run", mesh):
        snapshot.write("growing", torch.zeros(snapshot.step + 1, dtype=torch.float64))
    statistic = tmp_path / "time_statistics.h5"

    with pytest.raises(ValueError, match="growing"):
        window_statistic(tmp_path / "run", statistic, ["growing"], 0, 1, 1)

    assert not statistic.exists()
