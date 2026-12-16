"""The stress closures the cases offer, with the dataset name of their dissipation."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import ClassVar, override

from specflow.mesh import Mesh
from specflow.numerics.dealiasing import TwoThirdsRule
from specflow.numerics.spectral import SphericalMask
from specflow.terms import StressClosure, StressClosureSmagorinsky


class Closure(ABC):
    """A stress closure of a case, with the dataset name of its dissipation rate."""

    dissipation_name: ClassVar[str]

    @abstractmethod
    def term(self, mesh: Mesh, viscosity: float, velocity: str) -> StressClosure:
        """Return the closure's term on ``mesh`` beside the molecular viscosity."""

    @abstractmethod
    def parameters(self) -> dict[str, float | int | str]:
        """Return the closure's name and constants, as one family of the run info."""

    @abstractmethod
    def description(self) -> str:
        """Return the closure's parameters, for the header of a benchmark."""


@dataclass(frozen=True)
class Smagorinsky(Closure):
    r"""Smagorinsky's closure at $\Delta = \pi / \kappa_\text{max}$, filtered by 2/3."""

    dissipation_name: ClassVar[str] = "residual_dissipation_rate"
    coefficient: float = 0.17

    @override
    def term(self, mesh: Mesh, viscosity: float, velocity: str) -> StressClosure:
        return StressClosureSmagorinsky(
            velocity=velocity,
            coefficient=self.coefficient,
            width=mesh.length / (TwoThirdsRule.radius * mesh.points),
            filter_spectral=SphericalMask(TwoThirdsRule.radius),
        )

    @override
    def parameters(self) -> dict[str, float | int | str]:
        return {"name": "smagorinsky", "coefficient": self.coefficient}

    @override
    def description(self) -> str:
        return (
            f"Smagorinsky coefficient {self.coefficient}, width pi / kappa_max, "
            "filter the 2/3 mask"
        )
