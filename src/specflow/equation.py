"""The evolution law of one variable: a sum of terms, optionally projected."""

from collections.abc import Callable, Iterable, Mapping, Sequence

import torch

from specflow.physics.stochastic import StochasticProcess
from specflow.terms import LinearTerm, NonlinearTerm, State, Term

type Projection = Callable[[torch.Tensor], torch.Tensor]


class Equation:
    """The tendency of one variable: its linear operator plus its nonlinear tendency.

    ``name`` names the equation's group in a snapshot, ``reads`` merges the reads of
    the terms and ``stochastic_processes`` lists once each stochastic process the
    terms read.
    ``linear_operator`` is the sum of the linear terms' multipliers, zero without
    linear terms. Only the nonlinear tendency and the contributions are projected;
    the linear operator commutes with the projection.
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
        self._terms_by_name = {term.name: term for term in self.terms}
        self.reads = merge_reads(term.reads for term in self.terms)
        self.stochastic_processes = unique_processes(
            process
            for term in self._nonlinear_terms
            for process in term.stochastic_processes
        )
        self.linear_operator = _sum_multipliers(self._linear_terms)

    def _validate(self) -> None:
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

    def contribution(self, term: str, state: State, time: float) -> torch.Tensor:
        """Return one term's projected contribution in spectral space.

        Raises:
            ValueError: No term of the equation has this name.
        """
        if term not in self._terms_by_name:
            raise ValueError(f"equation {self.name!r} has no term {term!r}")
        instance = self._terms_by_name[term]
        if isinstance(instance, NonlinearTerm):
            contribution = instance.contribution(state, time)
        else:
            contribution = instance.multiplier * state[self.variable]
        if self.projection is not None:
            contribution = self.projection(contribution)
        return contribution

    def contributions(self, state: State, time: float) -> dict[str, torch.Tensor]:
        """Return each term's projected contribution in spectral space, by term name."""
        return {
            term.name: self.contribution(term.name, state, time) for term in self.terms
        }


def merge_reads(
    reads: Iterable[Mapping[str, tuple[int, ...]]],
) -> dict[str, tuple[int, ...]]:
    """Merge reads into one mapping.

    Raises:
        ValueError: A key is read with two component shapes.
    """
    merged: dict[str, tuple[int, ...]] = {}
    for one in reads:
        for key, components in one.items():
            if merged.setdefault(key, components) != components:
                raise ValueError(
                    f"terms read {key!r} with component shapes "
                    f"{merged[key]} and {components}"
                )
    return merged


def unique_processes(
    processes: Iterable[StochasticProcess],
) -> tuple[StochasticProcess, ...]:
    """Keep each stochastic process once, in order of first appearance."""
    unique: dict[int, StochasticProcess] = {}
    for process in processes:
        unique.setdefault(id(process), process)
    return tuple(unique.values())


def _sum_multipliers(terms: Sequence[LinearTerm]) -> torch.Tensor:
    linear_operator = torch.zeros(())
    for term in terms:
        linear_operator = linear_operator + term.multiplier
    return linear_operator
