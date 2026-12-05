"""The evolution law of one variable: a sum of terms, optionally projected."""

from collections.abc import Callable, Iterable, Mapping, Sequence

from specflow.expressions import Expression
from specflow.numerics.operations import Constant
from specflow.physics.stochastic import StochasticProcess
from specflow.terms import NonlinearTerm, Term

type Projection = Callable[[Expression], Expression]


class Equation:
    """The tendency of one variable: its linear operator plus its nonlinear tendency.

    ``name`` names the equation's group in a snapshot, ``reads`` merges the reads of
    the terms and ``stochastic_processes`` lists once each stochastic process the
    terms read. ``projection`` builds the projection of an expression, such as
    ``Project``. Only the nonlinear tendency and the contributions are projected;
    the linear operator commutes with the projection. Each method builds expressions:
    ``state`` holds the expression of each variable, by name.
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

    def linear_operator(self) -> Expression:
        """Return the sum of the linear terms' multipliers, zero without any."""
        return _sum([term.multiplier for term in self._linear_terms])

    def nonlinear_tendency(
        self, state: Mapping[str, Expression], time: Expression
    ) -> Expression:
        """Return the projected sum of the nonlinear contributions in spectral space.

        It is zero, and not projected, without nonlinear terms.
        """
        if not self._nonlinear_terms:
            return Constant(0.0)
        contributions = [t.contribution(state, time) for t in self._nonlinear_terms]
        return self._projected(_sum(contributions))

    def contribution(
        self, term: str, state: Mapping[str, Expression], time: Expression
    ) -> Expression:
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
        return self._projected(contribution)

    def contributions(
        self, state: Mapping[str, Expression], time: Expression
    ) -> dict[str, Expression]:
        """Return each term's projected contribution in spectral space, by term name."""
        return {
            term.name: self.contribution(term.name, state, time) for term in self.terms
        }

    def _projected(self, expression: Expression) -> Expression:
        if self.projection is None:
            return expression
        return self.projection(expression)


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


def _sum(expressions: Sequence[Expression]) -> Expression:
    if not expressions:
        return Constant(0.0)
    total = expressions[0]
    for expression in expressions[1:]:
        total = total + expression
    return total
