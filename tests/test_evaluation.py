import logging
import math
import re
from collections.abc import Callable
from typing import Any

import pytest
import torch

from specflow.decomposition import SerialDecomposition
from specflow.mesh import Mesh
from specflow.processing import operators, scales
from specflow.processing.diagnostics import (
    dissipation_rate,
    divergence_rms,
    enstrophy,
    fluctuation_kinetic_energy,
    kinetic_energy,
)
from specflow.processing.evaluation import Plan, Request, apply, evaluate, variable
from specflow.processing.operators import curl, to_physical, to_spectral, z_slice
from specflow.processing.spectra import Shells, energy_spectrum

POINTS = 8
LOGGER = "specflow.processing.evaluation"
INPUT_NAMES = ("mesh", "velocity_spectral")
VELOCITY_PHYSICAL = apply(to_physical, variable("velocity"))

type AddFunction = Callable[[Callable[..., torch.Tensor]], None]


def make_mesh(dimension: int = 3) -> Mesh:
    return Mesh(POINTS, 2 * math.pi, dimension, SerialDecomposition(POINTS, dimension))


def random_velocity_spectral(mesh: Mesh) -> torch.Tensor:
    generator = torch.Generator().manual_seed(0)
    shape = (mesh.dimension, *mesh.physical_shape)
    velocity_physical = torch.randn(shape, generator=generator, dtype=mesh.dtype)
    return mesh.decomposition.to_spectral(velocity_physical)


def velocity_maximum(mesh: Mesh, velocity_physical: torch.Tensor) -> torch.Tensor:
    return mesh.decomposition.max(velocity_physical.abs())


def clip(
    mesh: Mesh, field_physical: torch.Tensor, *, lower: float, upper: float = 1.0
) -> torch.Tensor:
    return field_physical.clamp(lower, upper)


@pytest.fixture
def add_function(monkeypatch: pytest.MonkeyPatch) -> AddFunction:
    def add(function: Callable[..., torch.Tensor]) -> None:
        monkeypatch.setattr(function, "__module__", operators.__name__)
        monkeypatch.setattr(operators, function.__name__, function, raising=False)

    return add


def logged_plan(caplog: pytest.LogCaptureFixture) -> list[list[str]]:
    [record] = [record for record in caplog.records if record.name == LOGGER]
    lines = record.getMessage().splitlines()[1:]
    return [re.split(r" {2,}", line.strip()) for line in lines]


def test_a_function_requested_by_object_equals_a_direct_call() -> None:
    mesh = make_mesh()
    velocity_spectral = random_velocity_spectral(mesh)

    results = evaluate(
        {"kinetic_energy": kinetic_energy},
        {"mesh": mesh, "velocity_spectral": velocity_spectral},
    )

    assert list(results) == ["kinetic_energy"]
    assert torch.equal(
        results["kinetic_energy"], kinetic_energy(mesh, velocity_spectral)
    )


def test_several_requests_equal_direct_calls() -> None:
    mesh = make_mesh()
    shells = Shells(mesh)
    velocity_spectral = random_velocity_spectral(mesh)

    results = evaluate(
        {
            "kinetic_energy": kinetic_energy,
            "enstrophy": enstrophy,
            "divergence_rms": divergence_rms,
            "energy_spectrum": energy_spectrum,
        },
        {"mesh": mesh, "shells": shells, "velocity_spectral": velocity_spectral},
    )

    assert list(results) == [
        "kinetic_energy",
        "enstrophy",
        "divergence_rms",
        "energy_spectrum",
    ]
    assert torch.equal(results["enstrophy"], enstrophy(mesh, velocity_spectral))
    assert torch.equal(
        results["divergence_rms"], divergence_rms(mesh, velocity_spectral)
    )
    assert torch.equal(
        results["energy_spectrum"], energy_spectrum(shells, velocity_spectral)
    )


def test_the_scales_are_requested_like_any_diagnostic() -> None:
    mesh = make_mesh()
    shells = Shells(mesh)
    velocity_spectral = random_velocity_spectral(mesh)
    viscosity = 0.01

    results = evaluate(
        {
            "rms_velocity": scales.rms_velocity,
            "taylor_microscale": scales.taylor_microscale,
            "taylor_reynolds_number": scales.taylor_reynolds_number,
            "kolmogorov_length": scales.kolmogorov_length,
            "kolmogorov_time": scales.kolmogorov_time,
            "resolution": scales.resolution,
            "integral_length": apply(scales.integral_length, energy_spectrum),
            "large_eddy_time": apply(scales.large_eddy_time, energy_spectrum),
        },
        {
            "mesh": mesh,
            "shells": shells,
            "viscosity": viscosity,
            "velocity_spectral": velocity_spectral,
        },
    )

    energy = fluctuation_kinetic_energy(mesh, velocity_spectral)
    dissipation = dissipation_rate(mesh, velocity_spectral, viscosity)
    spectrum = energy_spectrum(shells, velocity_spectral)
    expected = {
        "rms_velocity": scales.rms_velocity(energy),
        "taylor_microscale": scales.taylor_microscale(energy, dissipation, viscosity),
        "taylor_reynolds_number": scales.taylor_reynolds_number(
            energy, dissipation, viscosity
        ),
        "kolmogorov_length": scales.kolmogorov_length(dissipation, viscosity),
        "kolmogorov_time": scales.kolmogorov_time(dissipation, viscosity),
        "resolution": scales.resolution(mesh, dissipation, viscosity),
        "integral_length": scales.integral_length(spectrum, shells.wavenumbers),
        "large_eddy_time": scales.large_eddy_time(spectrum, shells.wavenumbers),
    }
    assert results.keys() == expected.keys()
    for name, value in expected.items():
        assert torch.equal(results[name], value)


def test_apply_takes_a_variable_and_options() -> None:
    mesh = make_mesh()
    velocity_spectral = random_velocity_spectral(mesh)

    results = evaluate(
        {"slice": apply(z_slice, apply(to_physical, variable("velocity")), index=3)},
        {"mesh": mesh, "velocity_spectral": velocity_spectral},
    )

    velocity_physical = mesh.decomposition.to_physical(velocity_spectral)
    assert torch.equal(results["slice"], velocity_physical[..., 3])


def test_apply_chains() -> None:
    mesh = make_mesh()
    velocity_spectral = random_velocity_spectral(mesh)
    vorticity_physical = apply(to_physical, apply(curl, variable("velocity")))

    results = evaluate(
        {"slice": apply(z_slice, vorticity_physical, index=2)},
        {"mesh": mesh, "velocity_spectral": velocity_spectral},
    )

    vorticity_spectral = mesh.curl_3d(velocity_spectral)
    expected = mesh.decomposition.to_physical(vorticity_spectral)[..., 2]
    assert torch.equal(results["slice"], expected)


def test_a_shared_node_is_computed_once_and_freed_after_its_last_reader(
    caplog: pytest.LogCaptureFixture,
) -> None:
    mesh = make_mesh()
    velocity_spectral = random_velocity_spectral(mesh)
    vorticity_physical = apply(to_physical, apply(curl, variable("velocity")))
    requests = {
        "vorticity_slice": apply(z_slice, vorticity_physical, index=1),
        "kinetic_energy": kinetic_energy,
        "vorticity_plane": apply(z_slice, vorticity_physical, index=2),
    }

    with caplog.at_level(logging.DEBUG, logger=LOGGER):
        results = evaluate(
            requests, {"mesh": mesh, "velocity_spectral": velocity_spectral}
        )

    vorticity = "to_physical(curl(velocity_spectral))"
    assert logged_plan(caplog) == [
        ["0", "curl(velocity_spectral)"],
        ["1", vorticity, "frees 0"],
        ["2", f"z_slice({vorticity}, index=1)", "output vorticity_slice"],
        ["3", "kinetic_energy", "output kinetic_energy"],
        ["4", f"z_slice({vorticity}, index=2)", "output vorticity_plane; frees 1"],
    ]
    vorticity_spectral = mesh.curl_3d(velocity_spectral)
    expected = mesh.decomposition.to_physical(vorticity_spectral)[..., 2]
    assert torch.equal(results["vorticity_plane"], expected)


def test_a_requested_node_is_never_freed(caplog: pytest.LogCaptureFixture) -> None:
    mesh = make_mesh()
    velocity_spectral = random_velocity_spectral(mesh)
    vorticity_physical = apply(to_physical, apply(curl, variable("velocity")))
    requests = {
        "vorticity_physical": vorticity_physical,
        "vorticity_slice": apply(z_slice, vorticity_physical),
    }

    with caplog.at_level(logging.DEBUG, logger=LOGGER):
        results = evaluate(
            requests, {"mesh": mesh, "velocity_spectral": velocity_spectral}
        )

    vorticity = "to_physical(curl(velocity_spectral))"
    assert logged_plan(caplog) == [
        ["0", "curl(velocity_spectral)"],
        ["1", vorticity, "output vorticity_physical; frees 0"],
        ["2", f"z_slice({vorticity}, index=0)", "output vorticity_slice"],
    ]
    vorticity_spectral = mesh.curl_3d(velocity_spectral)
    expected = mesh.decomposition.to_physical(vorticity_spectral)
    assert torch.equal(results["vorticity_physical"], expected)


def test_the_inputs_are_left_untouched() -> None:
    mesh = make_mesh()
    velocity_spectral = random_velocity_spectral(mesh)
    original_spectral = velocity_spectral.clone()
    inputs = {"mesh": mesh, "velocity_spectral": velocity_spectral}

    evaluate(
        {
            "kinetic_energy": kinetic_energy,
            "slice": apply(z_slice, apply(to_physical, variable("velocity"))),
        },
        inputs,
    )

    assert inputs == {"mesh": mesh, "velocity_spectral": velocity_spectral}
    assert torch.equal(velocity_spectral, original_spectral)


def test_the_plan_is_logged_once_at_info_level(
    caplog: pytest.LogCaptureFixture,
) -> None:
    mesh = make_mesh()
    inputs = {"mesh": mesh, "velocity_spectral": random_velocity_spectral(mesh)}

    with caplog.at_level(logging.INFO, logger=LOGGER):
        plan = Plan({"kinetic_energy": kinetic_energy}, inputs.keys())
        plan.evaluate(inputs)
        plan.evaluate(inputs)

    records = [record for record in caplog.records if record.name == LOGGER]
    assert [record.levelno for record in records] == [logging.INFO]


def test_the_plan_of_each_evaluate_call_is_logged_at_debug_level(
    caplog: pytest.LogCaptureFixture,
) -> None:
    mesh = make_mesh()
    inputs = {"mesh": mesh, "velocity_spectral": random_velocity_spectral(mesh)}

    with caplog.at_level(logging.DEBUG, logger=LOGGER):
        evaluate({"kinetic_energy": kinetic_energy}, inputs)
        evaluate({"kinetic_energy": kinetic_energy}, inputs)

    records = [record for record in caplog.records if record.name == LOGGER]
    assert [record.levelno for record in records] == [logging.DEBUG, logging.DEBUG]
    assert records[0].getMessage() == records[1].getMessage()


def test_an_omitted_option_takes_its_default(
    caplog: pytest.LogCaptureFixture,
) -> None:
    mesh = make_mesh()
    velocity_spectral = random_velocity_spectral(mesh)
    requests = {
        "default": apply(z_slice, VELOCITY_PHYSICAL),
        "explicit": apply(z_slice, VELOCITY_PHYSICAL, index=0),
    }

    with caplog.at_level(logging.DEBUG, logger=LOGGER):
        results = evaluate(
            requests, {"mesh": mesh, "velocity_spectral": velocity_spectral}
        )

    assert logged_plan(caplog) == [
        ["0", "to_physical(velocity_spectral)"],
        [
            "1",
            "z_slice(to_physical(velocity_spectral), index=0)",
            "output default, explicit; frees 0",
        ],
    ]
    assert torch.equal(results["default"], results["explicit"])


def test_a_function_by_object_and_through_apply_is_one_node(
    caplog: pytest.LogCaptureFixture,
) -> None:
    mesh = make_mesh()
    inputs = {"mesh": mesh, "velocity_spectral": random_velocity_spectral(mesh)}

    with caplog.at_level(logging.DEBUG, logger=LOGGER):
        evaluate(
            {"by_object": kinetic_energy, "applied": apply(kinetic_energy)}, inputs
        )

    assert logged_plan(caplog) == [["0", "kinetic_energy", "output by_object, applied"]]


def test_options_are_sorted_with_their_defaults_filled(
    caplog: pytest.LogCaptureFixture, add_function: AddFunction
) -> None:
    add_function(clip)
    mesh = make_mesh()
    velocity_spectral = random_velocity_spectral(mesh)
    requests = {
        "first": apply(clip, VELOCITY_PHYSICAL, upper=1.0, lower=-0.5),
        "second": apply(clip, VELOCITY_PHYSICAL, lower=-0.5),
    }

    with caplog.at_level(logging.DEBUG, logger=LOGGER):
        results = evaluate(
            requests, {"mesh": mesh, "velocity_spectral": velocity_spectral}
        )

    form = "clip(to_physical(velocity_spectral), lower=-0.5, upper=1.0)"
    assert logged_plan(caplog) == [
        ["0", "to_physical(velocity_spectral)"],
        ["1", form, "output first, second; frees 0"],
    ]
    velocity = mesh.decomposition.to_physical(velocity_spectral)
    assert torch.equal(results["first"], velocity.clamp(-0.5, 1.0))


def test_a_physical_name_is_the_transform_of_the_spectral_input(
    caplog: pytest.LogCaptureFixture, add_function: AddFunction
) -> None:
    add_function(velocity_maximum)
    mesh = make_mesh()
    velocity_spectral = random_velocity_spectral(mesh)
    requests = {
        "velocity_maximum": velocity_maximum,
        "velocity_physical": VELOCITY_PHYSICAL,
    }

    with caplog.at_level(logging.DEBUG, logger=LOGGER):
        results = evaluate(
            requests, {"mesh": mesh, "velocity_spectral": velocity_spectral}
        )

    assert logged_plan(caplog) == [
        ["0", "to_physical(velocity_spectral)", "output velocity_physical"],
        ["1", "velocity_maximum", "output velocity_maximum"],
    ]
    velocity_physical = mesh.decomposition.to_physical(velocity_spectral)
    assert torch.equal(
        results["velocity_maximum"], velocity_maximum(mesh, velocity_physical)
    )


def test_a_spectral_name_is_the_transform_of_the_physical_input(
    caplog: pytest.LogCaptureFixture,
) -> None:
    mesh = make_mesh()
    velocity_physical = mesh.decomposition.to_physical(random_velocity_spectral(mesh))

    with caplog.at_level(logging.DEBUG, logger=LOGGER):
        results = evaluate(
            {"kinetic_energy": kinetic_energy},
            {"mesh": mesh, "velocity_physical": velocity_physical},
        )

    assert logged_plan(caplog) == [
        ["0", "to_spectral(velocity_physical)"],
        ["1", "kinetic_energy", "output kinetic_energy; frees 0"],
    ]
    expected = kinetic_energy(mesh, to_spectral(mesh, velocity_physical))
    assert torch.equal(results["kinetic_energy"], expected)


def test_an_unknown_name_is_refused_without_chaining_conversions() -> None:
    with pytest.raises(ValueError, match="'velocity_spectral', read by kinetic_energy"):
        Plan({"kinetic_energy": kinetic_energy}, ["mesh"])


def test_a_variable_without_its_input_is_refused() -> None:
    with pytest.raises(ValueError, match="'pressure' has no input pressure_spectral"):
        Plan({"pressure": apply(to_physical, variable("pressure"))}, INPUT_NAMES)


def test_a_function_outside_the_processing_modules_is_refused() -> None:
    def kinetic_energy(mesh: Mesh, velocity_spectral: torch.Tensor) -> torch.Tensor:
        return velocity_spectral

    with pytest.raises(ValueError, match="'kinetic_energy' is not a public function"):
        Plan({"kinetic_energy": kinetic_energy}, INPUT_NAMES)


@pytest.mark.parametrize("request_", [z_slice, apply(z_slice, index=1)])
def test_a_missing_operator_input_is_refused(request_: Request) -> None:
    with pytest.raises(ValueError, match="z_slice needs an argument"):
        Plan({"slice": request_}, INPUT_NAMES)


def test_an_unexpected_operator_input_is_refused() -> None:
    request = apply(kinetic_energy, variable("velocity"))

    with pytest.raises(ValueError, match="kinetic_energy takes no argument"):
        Plan({"kinetic_energy": request}, INPUT_NAMES)


def test_an_unknown_option_is_refused() -> None:
    request = apply(z_slice, VELOCITY_PHYSICAL, plane=1)

    with pytest.raises(ValueError, match="z_slice has no option plane"):
        Plan({"slice": request}, INPUT_NAMES)


def test_a_missing_option_is_refused(add_function: AddFunction) -> None:
    add_function(clip)

    with pytest.raises(ValueError, match="clip needs the option lower"):
        Plan({"clipped": apply(clip, VELOCITY_PHYSICAL)}, INPUT_NAMES)


def test_an_option_that_is_not_a_literal_is_refused() -> None:
    index: Any = torch.tensor(1)
    request = apply(z_slice, VELOCITY_PHYSICAL, index=index)

    with pytest.raises(ValueError, match="option index of z_slice is not a literal"):
        Plan({"slice": request}, INPUT_NAMES)


def test_a_tuple_of_literals_is_a_literal(add_function: AddFunction) -> None:
    add_function(clip)
    request = apply(clip, VELOCITY_PHYSICAL, lower=-0.5, upper=(1.0, ("a", True)))

    Plan({"clipped": request}, INPUT_NAMES)


def test_a_name_defined_twice_is_refused(add_function: AddFunction) -> None:
    def kinetic_energy(mesh: Mesh, velocity_spectral: torch.Tensor) -> torch.Tensor:
        return velocity_spectral

    add_function(kinetic_energy)

    with pytest.raises(ValueError, match="kinetic_energy is defined twice"):
        Plan({}, INPUT_NAMES)


def test_a_function_named_like_an_input_is_refused() -> None:
    input_names = [*INPUT_NAMES, "shells", "kinetic_energy", "enstrophy"]

    with pytest.raises(ValueError, match="inputs named like functions: enstrophy, ki"):
        Plan({"divergence_rms": divergence_rms}, input_names)
