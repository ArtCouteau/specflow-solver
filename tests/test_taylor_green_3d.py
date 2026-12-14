from pathlib import Path

import h5py
import pytest
import torch

import taylor_green_3d

OWN_BENCHMARK = taylor_green_3d.DATA / "taylor_green_3d_32.dat"
SMAGORINSKY_BENCHMARK = taylor_green_3d.DATA / "taylor_green_3d_32_smagorinsky.dat"
CARREAU_BENCHMARK = taylor_green_3d.DATA / "taylor_green_3d_32_carreau.dat"
BENCHMARK_POINTS = 32
OWN_BENCHMARK_REYNOLDS = 100
REYNOLDS = 1250
VISCOSITY = 1 / REYNOLDS
CPU = torch.device("cpu")
HELICITY_ROUND_OFF = 1e-12
SHORT_POINTS = 16
SHORT_END = 0.5
SHORT_TOLERANCE = 1e-3
SPECTRUM_FINE_POINTS = 24
GPU_RTOL = 1e-8
GPU_POINTS = 64
GPU_END = 5.0
DIFFUSION_TARGET = 0.5
SPECTRUM_ROUND_OFF = 1e-12


def read_rows(path: Path) -> torch.Tensor:
    rows = [
        [float(value) for value in line.split()]
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.startswith("#")
    ]
    return torch.tensor(rows, dtype=torch.float64)


def read_columns(path: Path) -> dict[str, torch.Tensor]:
    names = path.read_text(encoding="utf-8").splitlines()[3].split()[1:]
    rows = read_rows(path)
    return {name: rows[:, index] for index, name in enumerate(names)}


def assert_reproduces(output: Path, benchmark: Path, rtol: float = 1e-10) -> None:
    columns, expected = read_columns(output), read_columns(benchmark)
    assert columns.keys() == expected.keys()
    assert torch.equal(columns["step"], expected["step"])
    for name in columns.keys() - {"step", "helicity"}:
        torch.testing.assert_close(columns[name], expected[name], rtol=rtol, atol=0)
    bound = 2 * torch.sqrt(columns["energy"] * columns["enstrophy"])
    assert torch.all(columns["helicity"].abs() <= HELICITY_ROUND_OFF * bound)


def assert_rate_is_minus_the_total_dissipation(
    path: Path, closure_column: str | None
) -> None:
    columns = read_columns(path)
    total = columns["dissipation_rate"].clone()
    if closure_column is not None:
        total += columns[closure_column]
    torch.testing.assert_close(
        columns["kinetic_energy_rate"], -total, rtol=1e-10, atol=0
    )


@pytest.fixture
def cuda() -> torch.device:
    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA device")
    return torch.device("cuda")


def read_datasets(path: Path) -> dict[str, torch.Tensor]:
    entries: dict[str, torch.Tensor] = {}

    def collect(name: str, item: object) -> None:
        if isinstance(item, h5py.Dataset) and name != "commit":
            entries[name] = torch.from_numpy(item[()])

    with h5py.File(path, "r") as file:
        file.visititems(collect)
    return entries


def run_limited(
    output: Path, closure: taylor_green_3d.Closure | None, device: torch.device
) -> None:
    case = taylor_green_3d.build(
        GPU_POINTS,
        REYNOLDS,
        output,
        closure,
        device,
        diffusion_target=DIFFUSION_TARGET,
    )
    case.run(GPU_END)


def test_the_32_run_reproduces_our_own_benchmark_at_every_output_time(
    tmp_path: Path,
) -> None:
    output = tmp_path / OWN_BENCHMARK.name

    taylor_green_3d.write_benchmark(
        output, BENCHMARK_POINTS, OWN_BENCHMARK_REYNOLDS, None, CPU
    )

    rows = read_rows(output)
    initial = rows[0, 2:5].tolist()
    closed_forms = [1 / 8, 3 / 8, 0.75 / OWN_BENCHMARK_REYNOLDS]
    assert initial == pytest.approx(closed_forms, rel=1e-12)
    assert_reproduces(output, OWN_BENCHMARK)
    assert_rate_is_minus_the_total_dissipation(OWN_BENCHMARK, None)


def test_the_32_run_with_smagorinsky_reproduces_its_benchmark(tmp_path: Path) -> None:
    output = tmp_path / SMAGORINSKY_BENCHMARK.name

    taylor_green_3d.write_benchmark(
        output, BENCHMARK_POINTS, REYNOLDS, taylor_green_3d.Smagorinsky(), CPU
    )

    rows = read_rows(output)
    initial = rows[0, 2:5].tolist()
    closed_forms = [1 / 8, 3 / 8, 0.75 * VISCOSITY]
    assert initial == pytest.approx(closed_forms, rel=1e-12)
    assert_reproduces(output, SMAGORINSKY_BENCHMARK)
    assert_rate_is_minus_the_total_dissipation(
        SMAGORINSKY_BENCHMARK, "residual_dissipation_rate"
    )


def test_the_32_run_with_carreau_reproduces_its_benchmark(tmp_path: Path) -> None:
    output = tmp_path / CARREAU_BENCHMARK.name

    taylor_green_3d.write_benchmark(
        output, BENCHMARK_POINTS, REYNOLDS, taylor_green_3d.Carreau(), CPU
    )

    assert_reproduces(output, CARREAU_BENCHMARK)
    assert_rate_is_minus_the_total_dissipation(
        CARREAU_BENCHMARK, "resolved_dissipation_rate"
    )


def test_a_short_coarse_run_matches_every_incompact3d_column(tmp_path: Path) -> None:
    case = taylor_green_3d.build(SHORT_POINTS, REYNOLDS, tmp_path)

    case.run(SHORT_END)

    assert case.reference is not None
    reference = taylor_green_3d.read_reference(case.reference)
    columns = taylor_green_3d.read_columns(tmp_path)
    errors = taylor_green_3d.column_errors(columns, reference, SHORT_END)
    assert errors.keys() == set(taylor_green_3d.REFERENCE_COLUMNS[1:])
    assert max(errors.values()) <= SHORT_TOLERANCE


def test_a_short_coarse_run_matches_a_finer_spectrum_over_its_resolved_band(
    tmp_path: Path,
) -> None:
    coarse, fine = tmp_path / "coarse", tmp_path / "fine"
    taylor_green_3d.build(SHORT_POINTS, REYNOLDS, coarse).run(SHORT_END)
    taylor_green_3d.build(SPECTRUM_FINE_POINTS, REYNOLDS, fine).run(SHORT_END)

    error = taylor_green_3d.spectrum_error(
        taylor_green_3d.read_spectrum(coarse, SHORT_END),
        taylor_green_3d.read_spectrum(fine, SHORT_END),
        SHORT_POINTS,
    )

    assert error <= SHORT_TOLERANCE


@pytest.mark.gpu
@pytest.mark.parametrize(
    ("benchmark", "reynolds", "closure"),
    [
        (OWN_BENCHMARK, OWN_BENCHMARK_REYNOLDS, None),
        (SMAGORINSKY_BENCHMARK, REYNOLDS, taylor_green_3d.Smagorinsky()),
        (CARREAU_BENCHMARK, REYNOLDS, taylor_green_3d.Carreau()),
    ],
    ids=["newtonian", "smagorinsky", "carreau"],
)
def test_the_32_runs_on_cuda_reproduce_the_cpu_benchmarks(
    tmp_path: Path,
    cuda: torch.device,
    benchmark: Path,
    reynolds: float,
    closure: taylor_green_3d.Closure | None,
) -> None:
    output = tmp_path / benchmark.name

    taylor_green_3d.write_benchmark(output, BENCHMARK_POINTS, reynolds, closure, cuda)

    assert_reproduces(output, benchmark, GPU_RTOL)


@pytest.mark.gpu
def test_smagorinsky_without_a_coefficient_is_the_newtonian_run(
    tmp_path: Path, cuda: torch.device
) -> None:
    newtonian, closed = tmp_path / "newtonian", tmp_path / "closed"

    run_limited(newtonian, None, cuda)
    run_limited(closed, taylor_green_3d.Smagorinsky(coefficient=0.0), cuda)

    for path in sorted(newtonian.iterdir()):
        expected = read_datasets(path)
        written = read_datasets(closed / path.name)
        assert expected.keys() <= written.keys()
        for key, content in expected.items():
            if key.endswith("spectrum"):
                bound = SPECTRUM_ROUND_OFF * content.abs().max().item()
                torch.testing.assert_close(
                    written[key], content, rtol=SPECTRUM_ROUND_OFF, atol=bound
                )
            else:
                assert torch.equal(written[key], content), (path.name, key)
