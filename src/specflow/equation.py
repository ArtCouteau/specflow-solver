"""The evolution law of one variable: a sum of terms, optionally projected."""

import math
import re
from collections.abc import Callable, Iterable, Mapping, Sequence

import torch

from specflow.mesh import Mesh
from specflow.processing.averages import rms
from specflow.terms import LinearTerm, NonlinearTerm, State, Term

type Projection = Callable[[torch.Tensor], torch.Tensor]

SNAKE_CASE = re.compile(r"[a-z][a-z0-9]*(_[a-z0-9]+)*")


class Equation:
    """The tendency of one variable: its linear operator plus its nonlinear tendency.

    ``name`` is snake_case and names the equation's group in a snapshot.
    ``linear_operator`` is the sum of the linear terms' multipliers, zero without
    linear terms. Only the nonlinear tendency and the contributions are projected;
    the linear operator commutes with the projection. ``reads`` merges the terms'
    ``reads``.
    """

    def __init__(
        self,
        name: str,
        variable: str,
        terms: Sequence[Term],
        projection: Projection | None = None,
    ) -> None:
        self.name = name
        self.variable = variable
        self.terms = tuple(terms)
        self.projection = projection
        self._linear_terms = [t for t in self.terms if not isinstance(t, NonlinearTerm)]
        self._nonlinear_terms = [t for t in self.terms if isinstance(t, NonlinearTerm)]
        self._validate()
        self.reads = merge_reads(term.reads for term in self.terms)
        self.linear_operator = _sum_multipliers(self._linear_terms)

    def _validate(self) -> None:
        if not self.name:
            raise ValueError("equation name is empty")
        if "/" in self.name:
            raise ValueError(f"equation name {self.name!r} holds a '/'")
        if not SNAKE_CASE.fullmatch(self.name):
            raise ValueError(f"equation name {self.name!r} is not snake_case")
        names: set[str] = set()
        for term in self.terms:
            if term.name in names:
                raise ValueError(f"term name {term.name!r} used twice in an equation")
            names.add(term.name)
        for term in self._linear_terms:
            if set(term.reads) != {self.variable}:
                raise ValueError(
                    f"linear term {term.name!r} reads {sorted(term.reads)}, "
                    f"expected only the variable {self.variable!r}"
                )

    def check_projected(self, mesh: Mesh, state: State) -> None:
        """Raise ``ValueError`` if the projection changes the variable in ``state``.

        The tolerance on the relative L2 change is the square root of the machine
        epsilon of the mesh's dtype; a zero variable passes, and a variable that is
        not finite raises. Without a projection there is nothing to check.
        """
        if self.projection is None:
            return
        field_spectral = state[self.variable]
        component_axes = field_spectral.ndim - mesh.dimension
        reference = rms(mesh, field_spectral, component_axes).item()
        if reference == 0:
            return
        change_spectral = self.projection(field_spectral) - field_spectral
        residual = rms(mesh, change_spectral, component_axes).item() / reference
        if not math.isfinite(residual):
            raise ValueError(f"initial {self.variable!r} is not finite")
        if residual > math.sqrt(torch.finfo(mesh.dtype).eps):
            raise ValueError(
                f"initial {self.variable!r} is not divergence-free: the projection "
                f"changes it by {residual:.3e} relative to its L2 norm"
            )

    def nonlinear_tendency(
        self, state: State, time: float, out_spectral: torch.Tensor
    ) -> None:
        """Write the projected sum of nonlinear contributions to ``out_spectral``."""
        out_spectral.zero_()
        if not self._nonlinear_terms:
            return
        for term in self._nonlinear_terms:
            out_spectral.add_(term.contribution(state, time))
        if self.projection is not None:
            out_spectral.copy_(self.projection(out_spectral))

    def contributions(self, state: State, time: float) -> dict[str, torch.Tensor]:
        """Return each term's projected contribution in spectral space, by term name."""
        contributions: dict[str, torch.Tensor] = {}
        for term in self.terms:
            if isinstance(term, NonlinearTerm):
                contribution = term.contribution(state, time)
            else:
                contribution = term.multiplier * state[self.variable]
            if self.projection is not None:
                contribution = self.projection(contribution)
            contributions[term.name] = contribution
        return contributions


def merge_reads(
    reads: Iterable[Mapping[str, tuple[int, ...]]],
) -> dict[str, tuple[int, ...]]:
    """Return the union of several ``reads``, raising if two disagree on a key."""
    merged: dict[str, tuple[int, ...]] = {}
    for one in reads:
        for key, components in one.items():
            if merged.setdefault(key, components) != components:
                raise ValueError(
                    f"terms read {key!r} with component shapes "
                    f"{merged[key]} and {components}"
                )
    return merged


def _sum_multipliers(terms: Sequence[LinearTerm]) -> torch.Tensor:
    linear_operator = torch.zeros(())
    for term in terms:
        linear_operator = linear_operator + term.multiplier
    return linear_operator
