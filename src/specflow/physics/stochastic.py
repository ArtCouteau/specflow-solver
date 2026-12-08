"""Stochastic processes: random values evolving independently of the flow."""

import math
from abc import ABC, abstractmethod
from collections.abc import Iterable, Mapping, Set
from dataclasses import dataclass, field
from typing import override

import torch

from specflow.graph.expressions import Capture


class StochasticProcess(ABC):
    """Real values on the CPU, advanced by a seeded CPU generator.

    The ``capture`` of the values reads them as ``advance`` updates them in place;
    a run finds the process through it in the plans that read it.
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
        self.capture = StochasticProcessValues(name, self.values, self)

    @property
    def saved(self) -> Mapping[str, torch.Tensor]:
        """The ``values`` and the ``generator`` state, the keys of a snapshot."""
        return {"values": self.values, "generator": self._generator.get_state()}

    def start(self) -> None:
        """Reseed the generator and draw the initial values."""
        self._generator.manual_seed(self._seed)
        self._draw_initial()

    def resume(self, saved: Mapping[str, torch.Tensor]) -> None:
        """Set the values and the generator from a copy of what ``saved`` returned."""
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


@dataclass(frozen=True, eq=False)
class StochasticProcessValues(Capture):
    """The capture of a stochastic process's values, which knows its process."""

    process: StochasticProcess = field(repr=False)


def stochastic_processes_read_by(
    captures: Iterable[Capture],
) -> tuple[StochasticProcess, ...]:
    """Return the processes whose values are among ``captures``, by name.

    Two processes of one name are refused, since they would share a snapshot group.
    """
    processes: dict[str, StochasticProcess] = {}
    for capture in captures:
        if not isinstance(capture, StochasticProcessValues):
            continue
        process = capture.process
        if processes.setdefault(process.name, process) is not process:
            raise ValueError(f"stochastic process name {process.name!r} used twice")
    return tuple(processes[name] for name in sorted(processes))


class OrnsteinUhlenbeckProcess(StochasticProcess):
    """Independent Ornstein-Uhlenbeck values, with the exact update of any step."""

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
    """Check that ``keys`` are ``expected``, naming every missing and unexpected key."""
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
