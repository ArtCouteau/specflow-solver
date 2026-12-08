import math

import pytest
import torch

from specflow.physics.stochastic import OrnsteinUhlenbeckProcess

CORRELATION_TIME = 0.5
DEVIATION = 0.7
SEED = 3


def make_process(
    numel: int = 6, seed: int = SEED, dtype: torch.dtype = torch.float64
) -> OrnsteinUhlenbeckProcess:
    process = OrnsteinUhlenbeckProcess(
        "forcing", numel, dtype, seed, CORRELATION_TIME, DEVIATION
    )
    process.start()
    return process


@pytest.mark.parametrize("time_step", [None, 0.01, 0.5, 5.0])
def test_the_steady_variance_is_the_deviation_squared(
    time_step: float | None,
) -> None:
    process = make_process(numel=40000)
    if time_step is not None:
        process.advance(time_step)

    values = process.values

    error = values.square().std() / math.sqrt(values.numel())
    assert abs(values.mean().item()) <= 3 * DEVIATION / math.sqrt(values.numel())
    assert abs(values.square().mean().item() - DEVIATION**2) <= 3 * error.item()


@pytest.mark.parametrize("substeps", [1, 2, 5])
def test_the_lag_correlation_is_exact_whatever_the_time_step(substeps: int) -> None:
    process = make_process(numel=40000)
    lag = 0.4
    before = process.values.clone()

    for _ in range(substeps):
        process.advance(lag / substeps)

    products = before * process.values / DEVIATION**2
    error = products.std() / math.sqrt(products.numel())
    expected = math.exp(-lag / CORRELATION_TIME)
    assert abs(products.mean().item() - expected) <= 3 * error.item()
