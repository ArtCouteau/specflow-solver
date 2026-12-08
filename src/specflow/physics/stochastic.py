r"""Stochastic processes: random values evolving independently of the flow.

A stochastic process holds real values on the CPU and a seeded CPU generator, so
that its sequence is the same on every device and every rank. Terms read its
values; the simulation alone starts, resumes and advances it, once after every
step, and stores what ``saved`` returns in each snapshot.
"""

import math
from abc import ABC, abstractmethod
from collections.abc import Mapping, Set
from typing import override

import torch


class StochasticProcess(ABC):
    """Real values on the CPU, advanced by a seeded CPU generator.

    The values are zero until ``start`` or ``resume``; ``start``, ``resume`` and
    ``advance`` overwrite them in place.

    Args:
        name: The key of the stochastic process in a snapshot.
        numel: The number of values, positive.
        dtype: A real floating dtype.
        seed: The seed of the generator, restored by ``start``.
    """

    def __init__(self, name: str, numel: int, dtype: torch.dtype, seed: int) -> None:
        if numel < 1:
            raise ValueError(f"number of values must be positive, got {numel}")
        if not dtype.is_floating_point:
            raise ValueError(f"dtype must be real floating, got {dtype}")
        self.name = name
        self._seed = seed
        self._generator = torch.Generator()
        self.values = torch.zeros(numel, dtype=dtype)

    @property
    def saved(self) -> Mapping[str, torch.Tensor]:
        """The ``values`` and the ``generator`` state, the keys of a snapshot."""
        return {"values": self.values, "generator": self._generator.get_state()}

    def start(self) -> None:
        """Reseed the generator and draw the initial values."""
        self._generator.manual_seed(self._seed)
        self._draw_initial()

    def resume(self, saved: Mapping[str, torch.Tensor]) -> None:
        """Set the values and the generator from what ``saved`` returned, copying them.

        Raises:
            ValueError: Keys are missing or unexpected, the values have another
                shape, or the generator state is not a ``torch.uint8`` state of
                the generator's size.
        """
        check_keys(
            saved.keys(),
            {"values", "generator"},
            f"stochastic process {self.name!r}",
            "keys",
        )
        values = saved["values"]
        if values.shape != self.values.shape:
            raise ValueError(
                f"values have shape {tuple(values.shape)}, "
                f"expected {tuple(self.values.shape)}"
            )
        generator = saved["generator"]
        if generator.dtype != torch.uint8:
            raise ValueError(
                f"generator state has dtype {generator.dtype}, expected torch.uint8"
            )
        expected_shape = self._generator.get_state().shape
        if generator.shape != expected_shape:
            raise ValueError(
                f"generator state has shape {tuple(generator.shape)}, "
                f"expected {tuple(expected_shape)}"
            )
        self._generator.set_state(generator.clone())
        self.values.copy_(values)

    @abstractmethod
    def advance(self, time_step: float) -> None:
        """Advance the values over a step of ``time_step``."""

    @abstractmethod
    def _draw_initial(self) -> None:
        """Overwrite the values with a draw of their initial distribution."""

    def _normal(self) -> torch.Tensor:
        return torch.randn(
            self.values.shape, generator=self._generator, dtype=self.values.dtype
        )


class OrnsteinUhlenbeckProcess(StochasticProcess):
    r"""Independent Ornstein-Uhlenbeck values, with the exact update of any step.

    The values start from their steady distribution, of mean 0 and standard
    deviation $\sigma$, and a step of $\Delta t$ maps them to
    $a e^{-\Delta t / \tau} + \sigma \sqrt{1 - e^{-2 \Delta t / \tau}} \, \xi$.

    Args:
        name: The key of the stochastic process in a snapshot.
        numel: The number of values, positive.
        dtype: A real floating dtype.
        seed: The seed of the generator, restored by ``start``.
        correlation_time: The correlation time $\tau$, positive and finite.
        deviation: The steady standard deviation $\sigma$ of each value,
            non-negative and finite.
    """

    def __init__(
        self,
        name: str,
        numel: int,
        dtype: torch.dtype,
        seed: int,
        correlation_time: float,
        deviation: float,
    ) -> None:
        if not (math.isfinite(correlation_time) and correlation_time > 0):
            raise ValueError(
                f"correlation time must be positive and finite, got {correlation_time}"
            )
        if not (math.isfinite(deviation) and deviation >= 0):
            raise ValueError(
                f"deviation must be non-negative and finite, got {deviation}"
            )
        super().__init__(name, numel, dtype, seed)
        self._correlation_time = correlation_time
        self._deviation = deviation

    @override
    def advance(self, time_step: float) -> None:
        ratio = time_step / self._correlation_time
        gain = self._deviation * math.sqrt(-math.expm1(-2 * ratio))
        noise = self._normal().mul_(gain)
        self.values.mul_(math.exp(-ratio)).add_(noise)

    @override
    def _draw_initial(self) -> None:
        self.values.copy_(self._normal()).mul_(self._deviation)


def check_keys(keys: Set[str], expected: Set[str], owner: str, noun: str) -> None:
    """Check that ``keys`` are ``expected``, naming every missing and unexpected key.

    Raises:
        ValueError: Keys are missing or unexpected.
    """
    problems: list[str] = []
    missing = sorted(expected - keys)
    if missing:
        problems.append(f"misses the {noun} {', '.join(map(repr, missing))}")
    unexpected = sorted(keys - expected)
    if unexpected:
        problems.append(
            f"holds the unexpected {noun} {', '.join(map(repr, unexpected))}"
        )
    if problems:
        raise ValueError(f"{owner} {' and '.join(problems)}")
