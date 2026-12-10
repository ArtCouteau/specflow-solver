from collections.abc import Callable, Mapping
from pathlib import Path

import h5py
import torch

import taylor_green_3d
from specflow.graph.expressions import Capture, Expression
from specflow.graph.plan import Plan
from specflow.graph.state import State
from specflow.mesh import Mesh
from specflow.numerics.components import Contraction
from specflow.numerics.dealiasing import TwoThirdsProduct
from specflow.numerics.reductions import VolumeAverage
from specflow.numerics.spectral import SphericalMask
from specflow.outputs import TimeSeries
from specflow.physics.kinematics import (
    StrainRatePhysical,
    StrainRateTensorPhysical,
    VelocityGradientPhysical,
)
from specflow.physics.rheology import (
    ResidualDissipationPhysical,
    ResidualStressPhysical,
    SmagorinskyStressPhysical,
)

A_PRIORI = "a_priori"
LES_MESHES = (64, 128)
COEFFICIENT = taylor_green_3d.Smagorinsky().coefficient
MOMENTS = (
    "stress_exact_model",
    "stress_exact_exact",
    "stress_model_model",
    "dissipation_exact",
    "dissipation_model",
    "dissipation_exact_exact",
    "dissipation_exact_model",
    "dissipation_model_model",
    "strain_rate_cube",
)
MEASURES = ("stress_correlation", "dissipation_correlation", "coefficient_squared")


def les_meshes(points: int, meshes: tuple[int, ...] = LES_MESHES) -> tuple[int, ...]:
    return tuple(les_points for les_points in meshes if les_points < points)


def moments(
    velocity: Expression, points: int, les_points: int
) -> dict[str, Expression]:
    mask = SphericalMask(TwoThirdsProduct.radius * les_points / points)
    width = taylor_green_3d.LENGTH / les_points
    gradient_physical = VelocityGradientPhysical(velocity * mask)
    exact_physical = ResidualStressPhysical(velocity, mask)
    model_physical = SmagorinskyStressPhysical(gradient_physical, COEFFICIENT, width)
    exact_dissipation = ResidualDissipationPhysical(exact_physical, gradient_physical)
    model_dissipation = ResidualDissipationPhysical(model_physical, gradient_physical)
    strain_rate = StrainRatePhysical(StrainRateTensorPhysical(gradient_physical))
    fields = (
        Contraction(exact_physical, model_physical),
        Contraction(exact_physical, exact_physical),
        Contraction(model_physical, model_physical),
        exact_dissipation,
        model_dissipation,
        exact_dissipation * exact_dissipation,
        exact_dissipation * model_dissipation,
        model_dissipation * model_dissipation,
        strain_rate**3,
    )
    return dict(zip(MOMENTS, fields, strict=True))


def series(
    points: int, meshes: tuple[int, ...] = LES_MESHES
) -> Callable[[State], dict[str, TimeSeries]]:
    def build(state: State) -> dict[str, TimeSeries]:
        velocity = state[taylor_green_3d.VELOCITY]
        requests = {
            f"{A_PRIORI}_{name}_{les_points}": VolumeAverage(moment)
            for les_points in les_meshes(points, meshes)
            for name, moment in moments(velocity, points, les_points).items()
        }
        if not requests:
            return {}
        interval = taylor_green_3d.REQUESTS_INTERVAL
        return {A_PRIORI: TimeSeries(requests, interval)}

    return build


def measures(
    stored: Mapping[str, Expression], les_points: int
) -> dict[str, Expression]:
    width = taylor_green_3d.LENGTH / les_points
    exact, model = stored["dissipation_exact"], stored["dissipation_model"]
    exact_variance = stored["dissipation_exact_exact"] - exact * exact
    model_variance = stored["dissipation_model_model"] - model * model
    covariance = stored["dissipation_exact_model"] - exact * model
    stress_squares = stored["stress_exact_exact"] * stored["stress_model_model"]
    return {
        "stress_correlation": stored["stress_exact_model"] / stress_squares**0.5,
        "dissipation_correlation": covariance
        / (exact_variance * model_variance) ** 0.5,
        "coefficient_squared": exact / (width**2 * stored["strain_rate_cube"]),
    }


def read(
    output: Path, points: int, meshes: tuple[int, ...] = LES_MESHES
) -> tuple[torch.Tensor, dict[int, dict[str, torch.Tensor]]]:
    with h5py.File(output / f"{A_PRIORI}.h5", "r") as file:
        time = taylor_green_3d.read_column(file, "time")
        stored = {
            les_points: {
                name: Capture(
                    f"{name}_{les_points}",
                    taylor_green_3d.read_column(
                        file, f"{A_PRIORI}_{name}_{les_points}"
                    ),
                )
                for name in MOMENTS
            }
            for les_points in les_meshes(points, meshes)
        }
    requests = {
        f"{name}_{les_points}": measure
        for les_points, captures in stored.items()
        for name, measure in measures(captures, les_points).items()
    }
    mesh = Mesh(2, taylor_green_3d.LENGTH, 3)
    results = Plan(requests, mesh, name="a priori measures").evaluate({})
    return time, {
        les_points: {name: results[f"{name}_{les_points}"] for name in MEASURES}
        for les_points in stored
    }
