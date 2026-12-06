"""The evolution law of one variable: a sum of terms, optionally projected."""

from collections.abc import Callable, Iterable, Mapping, Sequence

from specflow.graph.expressions import Constant, Expression
from specflow.physics.stochastic import StochasticProcess
from specflow.terms import NonlinearTerm, Term

type Projection = Callable[[Expression], Expression]


class Equation:
    """The tendency of one variable: its linear operator plus its nonlinear tendency.

    ``stochastic_processes`` lists once each stochastic process the terms read.
    ``projection`` builds the projection of an expression, such as ``Project``. Only
    the nonlinear tendency and the contributions are projected; the linear operator
    commutes with the projection. Each method builds expressions: ``state`` holds the
    expression of each variable, by name.
    """

    def __init__(
        self,
        variable: str,
        terms: Sequence[Term],
        projection: Projection | None = None,
    ) -> None:
        self.variable = variable
        self.terms = tuple(terms)
        self.projection = projection
        self._linear_terms = [t for t in self.terms if not isinstance(t, NonlinearTerm)]
        self._nonlinear_terms = [t for t in self.terms if isinstance(t, NonlinearTerm)]
        self.stochastic_processes = unique_processes(
            process
            for term in self._nonlinear_terms
            for process in term.stochastic_processes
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
        self, term: Term, state: Mapping[str, Expression], time: Expression
    ) -> Expression:
        """Return the projected contribution of one of the equation's terms.

        It is a nonlinear term's contribution, or a linear term's multiplier times the
        variable, in spectral space.

        Raises:
            ValueError: ``term`` is not a term of the equation.
        """
        if term not in self.terms:
            raise ValueError(
                f"{type(term).__name__} is not a term of the equation of "
                f"{self.variable!r}"
            )
        if isinstance(term, NonlinearTerm):
            contribution = term.contribution(state, time)
        else:
            contribution = term.multiplier * state[self.variable]
        return self._projected(contribution)

    def _projected(self, expression: Expression) -> Expression:
        if self.projection is None:
            return expression
        return self.projection(expression)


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
