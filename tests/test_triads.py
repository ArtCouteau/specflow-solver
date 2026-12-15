import math

import pytest
import torch

from specflow.equation import Equation
from specflow.graph.expressions import Capture
from specflow.graph.plan import Plan, evaluate
from specflow.graph.state import State
from specflow.mesh import Mesh
from specflow.numerics.dealiasing import PhaseShift, QuadraticDealiasing, TwoThirdsRule
from specflow.numerics.shells import ShellWavenumbers, logarithmic_bands
from specflow.numerics.components import RealInner
from specflow.numerics.spectral import Project
from specflow.physics.spectra import BudgetSpectrum
from specflow.physics.triads import (
    EdqnmModeToModeTransfer,
    EdqnmShellToShellTransfer,
    ModeToModePotential,
    ModeToModeTransfer,
    ModeToShellPotential,
    ModeToShellTransfer,
    ShellToShellTransfer,
)
from specflow.terms import AdvectionDivergenceFormVector, AdvectionRotationalFormVector
from specflow.terms.advection import Advection

POINTS = 12
LENGTH = 3.0
TOLERANCE = 1e-14
RATIO = 2**0.5
VISCOSITY = 0.05


def velocity_spectral(mesh: Mesh) -> torch.Tensor:
    generator = torch.Generator().manual_seed(0)
    shape = (mesh.dimension, *mesh.physical_shape)
    field_physical = torch.randn(shape, generator=generator, dtype=mesh.dtype)
    field_spectral = mesh.decomposition.to_spectral(field_physical)
    field_spectral.mul_(mesh.integer_wavenumbers_squared < (mesh.points / 3) ** 2)
    return evaluate(Project(Capture("field", field_spectral)), mesh)


def shell_width(mesh: Mesh) -> float:
    return 2 * math.pi / mesh.length


def band_matrix(transfer: torch.Tensor, bands: tuple[int, ...]) -> torch.Tensor:
    rows = [
        transfer[:, lower:upper].sum(-1)
        for lower, upper in zip(bands[:-1], bands[1:], strict=True)
    ]
    return torch.stack(rows)


def assert_round_off(
    actual: torch.Tensor, expected: torch.Tensor, scale: torch.Tensor
) -> None:
    atol = TOLERANCE * max(float(scale.abs().max().item()), 1.0)
    torch.testing.assert_close(actual, expected, rtol=0, atol=atol)


def advection(form: str, dealiasing: type[QuadraticDealiasing]) -> Advection:
    if form == "divergence":
        return AdvectionDivergenceFormVector(
            dealiasing, variable="velocity", velocity="velocity"
        )
    return AdvectionRotationalFormVector(dealiasing, velocity="velocity")


@pytest.mark.parametrize("dimension", [2, 3])
@pytest.mark.parametrize("dealiasing", [TwoThirdsRule, PhaseShift])
@pytest.mark.parametrize("form", ["divergence", "rotational"])
def test_the_transfer_summed_over_the_giving_bands_is_the_advection_budget(
    dimension: int, dealiasing: type[QuadraticDealiasing], form: str
) -> None:
    mesh = Mesh(POINTS, LENGTH, dimension)
    bands = logarithmic_bands(RATIO, mesh)
    state = State(mesh, ["velocity"])
    velocity = state["velocity"]
    term = advection(form, dealiasing)
    equation = Equation("velocity", [term], projection=Project)
    requests = {
        "transfer": ShellToShellTransfer(velocity, bands, dealiasing),
        "budget": BudgetSpectrum(
            velocity, equation.contribution(term, state, state["time"])
        ),
    }
    values = state.populate({"velocity": velocity_spectral(mesh)}, 0.0)

    results = Plan(requests, mesh, name="transfer").evaluate(values)

    transfer, budget = results["transfer"], results["budget"]
    assert transfer.shape == (len(bands) - 1, *budget.shape)
    assert budget.abs().max() > 1e3 * TOLERANCE
    assert_round_off(transfer.sum(0), budget, budget)


@pytest.mark.parametrize(
    ("dimension", "points", "edges"),
    [
        (2, POINTS, (1, 2, 3, 4, 6, 8, 9)),
        (3, 64, (1, 2, 3, 4, 6, 8, 11, 16, 23, 32, 45, 56)),
    ],
)
def test_the_band_to_band_transfer_is_antisymmetric(
    dimension: int, points: int, edges: tuple[int, ...]
) -> None:
    mesh = Mesh(points, LENGTH, dimension)
    bands = logarithmic_bands(RATIO, mesh)
    velocity = Capture("velocity", velocity_spectral(mesh))

    transfer = evaluate(ShellToShellTransfer(velocity, bands, TwoThirdsRule), mesh)

    matrix = band_matrix(transfer, bands)
    assert bands == edges
    assert matrix.abs().max() > 1e3 * TOLERANCE
    assert transfer[:, 0].abs().max() <= TOLERANCE * matrix.abs().max()
    assert_round_off(matrix, -matrix.T, matrix)


def mode_value(field: torch.Tensor, mesh: Mesh, n: tuple[int, ...]) -> torch.Tensor:
    stored = n if n[-1] >= 0 else tuple(-c for c in n)
    return field[tuple(c % mesh.points for c in stored)]


SAMPLED = {2: ((1, 0), (2, -3), (-1, 2)), 3: ((1, 0, 0), (2, -1, 0), (-1, 3, 0))}


@pytest.mark.parametrize("dimension", [2, 3])
@pytest.mark.parametrize("dealiasing", [TwoThirdsRule, PhaseShift])
@pytest.mark.parametrize("form", ["divergence", "rotational"])
def test_the_mode_to_shell_transfer_summed_over_the_shells_is_the_advection_budget(
    dimension: int, dealiasing: type[QuadraticDealiasing], form: str
) -> None:
    mesh = Mesh(POINTS, LENGTH, dimension)
    wavenumbers = SAMPLED[dimension]
    state = State(mesh, ["velocity"])
    velocity = state["velocity"]
    term = advection(form, dealiasing)
    equation = Equation("velocity", [term], projection=Project)
    requests = {
        "transfer": ModeToShellTransfer(velocity, wavenumbers),
        "budget": RealInner(
            velocity, equation.contribution(term, state, state["time"])
        ),
    }
    values = state.populate({"velocity": velocity_spectral(mesh)}, 0.0)

    results = Plan(requests, mesh, name="transfer").evaluate(values)

    totals = results["transfer"].sum(-1)
    budget = torch.stack([mode_value(results["budget"], mesh, n) for n in wavenumbers])
    assert budget.abs().min() > 1e3 * TOLERANCE
    assert_round_off(totals, budget, budget)


@pytest.mark.parametrize(
    ("dimension", "points", "first", "second"),
    [(2, POINTS, (2, 1), (1, -1)), (3, 16, (3, 1, 0), (1, -2, 0))],
)
def test_the_mode_to_mode_transfer_is_antisymmetric(
    dimension: int, points: int, first: tuple[int, ...], second: tuple[int, ...]
) -> None:
    mesh = Mesh(points, LENGTH, dimension)
    velocity = Capture("velocity", velocity_spectral(mesh))

    planes = evaluate(ModeToModeTransfer(velocity, (first, second)), mesh)

    forward = planes[0, second[0] % mesh.points, second[1] % mesh.points]
    backward = planes[1, first[0] % mesh.points, first[1] % mesh.points]
    assert forward.abs() > 1e3 * TOLERANCE
    assert_round_off(forward, -backward, forward)


@pytest.mark.parametrize(("dimension", "points"), [(2, POINTS), (3, 16)])
def test_the_potential_bounds_the_mode_to_mode_transfer(
    dimension: int, points: int
) -> None:
    mesh = Mesh(points, LENGTH, dimension)
    velocity = Capture("velocity", velocity_spectral(mesh))
    wavenumbers = SAMPLED[dimension]

    transfer = evaluate(ModeToModeTransfer(velocity, wavenumbers), mesh)
    potential = evaluate(ModeToModePotential(velocity, wavenumbers), mesh)

    assert potential.abs().max() > 1e3 * TOLERANCE
    assert (transfer.abs() - potential).max() <= TOLERANCE * potential.max()


@pytest.mark.parametrize("dimension", [2, 3])
def test_the_potential_bounds_the_mode_to_shell_transfer(dimension: int) -> None:
    mesh = Mesh(POINTS, LENGTH, dimension)
    velocity = Capture("velocity", velocity_spectral(mesh))
    wavenumbers = SAMPLED[dimension]

    transfer = evaluate(ModeToShellTransfer(velocity, wavenumbers), mesh)
    potential = evaluate(ModeToShellPotential(velocity, wavenumbers), mesh)

    assert potential.abs().max() > 1e3 * TOLERANCE
    assert (transfer.abs() - potential).max() <= TOLERANCE * potential.max()


def triad_modes() -> dict[tuple[int, int], torch.Tensor]:
    amplitudes = {(1, 0): 0.8 + 0.3j, (1, 2): -0.5 + 0.6j, (-2, -2): 0.4 - 0.7j}
    modes: dict[tuple[int, int], torch.Tensor] = {}
    for (n_x, n_y), amplitude in amplitudes.items():
        direction = torch.tensor([-n_y, n_x], dtype=torch.complex128)
        coefficients = amplitude * direction / math.hypot(n_x, n_y)
        modes[(n_x, n_y)] = coefficients
        modes[(-n_x, -n_y)] = coefficients.conj()
    return modes


def triad_velocity(
    mesh: Mesh, modes: dict[tuple[int, int], torch.Tensor]
) -> torch.Tensor:
    x, y = mesh.coordinates() * shell_width(mesh)
    velocity_physical = torch.zeros((2, *mesh.physical_shape), dtype=torch.complex128)
    for (n_x, n_y), coefficients in modes.items():
        wave = torch.exp(1j * (n_x * x + n_y * y))
        velocity_physical += coefficients[:, None, None] * wave
    return mesh.decomposition.to_spectral(velocity_physical.real.contiguous())


def triad_transfer(
    mesh: Mesh, modes: dict[tuple[int, int], torch.Tensor], bands: tuple[int, ...]
) -> torch.Tensor:
    def band(n: tuple[int, int]) -> int:
        return bands.index(round(math.hypot(*n)))

    count = len(bands) - 1
    expected = torch.zeros((count, count), dtype=torch.float64)
    for k, u_k in modes.items():
        for q, u_q in modes.items():
            p = (k[0] - q[0], k[1] - q[1])
            if p not in modes:
                continue
            wavenumbers_q = torch.tensor(q, dtype=torch.complex128) * shell_width(mesh)
            advecting = (modes[p] * 1j * wavenumbers_q).sum()
            product = (u_k.conj() * advecting * u_q).sum()
            expected[band(k), band(q)] -= product.real
    return expected


def test_the_transfer_of_one_triad_is_its_direct_sum_over_the_modes() -> None:
    mesh = Mesh(POINTS, LENGTH, 2)
    bands = (1, 2, 3, 4)
    modes = triad_modes()
    velocity = Capture("velocity", triad_velocity(mesh, modes))

    transfer = evaluate(ShellToShellTransfer(velocity, bands, TwoThirdsRule), mesh)

    matrix = band_matrix(transfer, bands) * shell_width(mesh)
    expected = triad_transfer(mesh, modes, bands)
    assert expected.abs().max() > 0.01
    assert_round_off(matrix, expected, expected)


def test_the_mode_to_mode_transfer_of_one_triad_has_its_closed_form() -> None:
    mesh = Mesh(POINTS, LENGTH, 2)
    modes = triad_modes()
    velocity = Capture("velocity", triad_velocity(mesh, modes))
    k = (1, 0)

    planes = evaluate(ModeToModeTransfer(velocity, (k,)), mesh)

    expected = torch.zeros((mesh.points, mesh.points), dtype=torch.float64)
    for q, u_q in modes.items():
        p = (k[0] - q[0], k[1] - q[1])
        if p in modes:
            wavenumbers_q = torch.tensor(q, dtype=torch.complex128) * shell_width(mesh)
            advecting = (modes[p] * 1j * wavenumbers_q).sum()
            product = (modes[k].conj() * advecting * u_q).sum()
            expected[q[0] % mesh.points, q[1] % mesh.points] = -product.real
    assert expected.abs().max() > 0.01
    assert_round_off(planes[0], expected, expected)


def edqnm_transfer(
    mesh: Mesh, spectrum: torch.Tensor, bands: tuple[int, ...]
) -> torch.Tensor:
    estimate = EdqnmShellToShellTransfer(
        Capture("spectrum", spectrum), bands, VISCOSITY
    )
    return Plan({"estimate": estimate}, mesh, name="edqnm").evaluate({})["estimate"]


def test_the_edqnm_band_to_band_transfer_is_antisymmetric() -> None:
    mesh = Mesh(32, LENGTH, 3)
    bands = logarithmic_bands(RATIO, mesh)
    shells = evaluate(ShellWavenumbers(), mesh).numel()
    generator = torch.Generator().manual_seed(0)
    spectrum = torch.rand(shells, generator=generator, dtype=torch.float64) + 0.1

    transfer = edqnm_transfer(mesh, spectrum, bands)

    matrix = band_matrix(transfer, bands)
    assert bands[:4] == (1, 2, 3, 4)
    assert matrix.abs().max() > 1e3 * TOLERANCE
    assert_round_off(matrix, -matrix.T, matrix)


def test_the_edqnm_transfer_vanishes_at_equipartition() -> None:
    mesh = Mesh(32, LENGTH, 3)
    bands = logarithmic_bands(RATIO, mesh)
    spectrum = evaluate(ShellWavenumbers(), mesh).square()

    transfer = edqnm_transfer(mesh, spectrum, bands)

    assert torch.equal(transfer, torch.zeros_like(transfer))


def one_shell_transfer(mesh: Mesh, shell: int, energy: float, receiver: int) -> float:
    width = shell_width(mesh)
    k, s = receiver * width, shell * width
    x = (s**2 + s**2 - k**2) / (2 * s * s)
    y = (k**2 + s**2 - s**2) / (2 * k * s)
    z = (k**2 + s**2 - s**2) / (2 * k * s)
    b = s / k * (x * y + z**3)

    def eta(wavenumber: float, spectrum: float) -> float:
        damping = 0.31
        return VISCOSITY * wavenumber**2 + damping * (wavenumber**3 * spectrum) ** 0.5

    theta = 1 / (eta(k, 0.0) + 2 * eta(s, energy))
    return width**2 * theta * k / s**2 * b * energy**2 * k**2


def test_the_edqnm_transfer_from_one_shell_has_its_closed_form() -> None:
    mesh = Mesh(32, LENGTH, 3)
    shells = evaluate(ShellWavenumbers(), mesh).numel()
    bands = tuple(range(1, shells + 1))
    shell, energy = 5, 1.7
    spectrum = torch.zeros(shells, dtype=torch.float64)
    spectrum[shell] = energy

    transfer = edqnm_transfer(mesh, spectrum, bands)

    expected = torch.zeros(shells, dtype=torch.float64)
    for receiver in range(1, 2 * shell + 1):
        if receiver != shell:
            expected[receiver] = one_shell_transfer(mesh, shell, energy, receiver)
    assert (expected[1:shell] > 0).all()
    assert (expected[shell + 1 : 2 * shell] > 0).all()
    assert_round_off(transfer[shell - 1], expected, expected)


def edqnm_planes(
    mesh: Mesh, spectrum: torch.Tensor, wavenumbers: tuple[tuple[int, int, int], ...]
) -> torch.Tensor:
    estimate = EdqnmModeToModeTransfer(
        Capture("spectrum", spectrum), wavenumbers, VISCOSITY
    )
    return Plan({"estimate": estimate}, mesh, name="edqnm").evaluate({})["estimate"]


def test_the_edqnm_mode_to_mode_transfer_vanishes_at_equipartition() -> None:
    mesh = Mesh(16, LENGTH, 3)
    spectrum = evaluate(ShellWavenumbers(), mesh).square()

    planes = edqnm_planes(mesh, spectrum, ((4, 0, 0), (3, -2, 0), (5, 5, 0)))

    assert torch.equal(planes, torch.zeros_like(planes))


def test_the_edqnm_mode_to_mode_transfer_is_antisymmetric() -> None:
    mesh = Mesh(16, LENGTH, 3)
    shells = evaluate(ShellWavenumbers(), mesh).numel()
    generator = torch.Generator().manual_seed(0)
    spectrum = torch.rand(shells, generator=generator, dtype=torch.float64) + 0.1
    first, second = (3, 1, 0), (-2, 4, 0)

    planes = edqnm_planes(mesh, spectrum, (first, second))

    forward = planes[0, second[0] % mesh.points, second[1] % mesh.points]
    backward = planes[1, first[0] % mesh.points, first[1] % mesh.points]
    assert forward.abs() > 1e3 * TOLERANCE
    assert_round_off(forward, -backward, forward)
