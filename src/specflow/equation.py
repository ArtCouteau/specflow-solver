"""The evolution law of one variable: a sum of terms, optionally projected."""

from collections.abc import Callable, Mapping, Sequence

from specflow.graph import total
from specflow.graph.expressions import Constant, Expression
from specflow.numerics.elementwise import Exp
from specflow.terms import NonlinearTerm, Term

type Projection = Callable[[Expression], Expression]


class Equation:
    """The tendency of one variable: its linear operator plus its nonlinear tendency."""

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

    def linear_operator(self) -> Expression:
        """Return the sum of the linear terms' multipliers, zero without any."""
        return total([term.multiplier for term in self._linear_terms])

    def integrating_factor(self, time_step: Expression) -> Expression:
        r"""Return $\exp(L \Delta t)$ for the linear operator $L$ and a time step."""
        return Exp(self.linear_operator() * time_step)

    def tendency(self, state: Mapping[str, Expression], time: Expression) -> Expression:
        """Return the linear operator times the variable plus the nonlinear tendency."""
        return self.linear_operator() * state[self.variable] + self.nonlinear_tendency(
            state, time
        )

    def nonlinear_tendency(
        self, state: Mapping[str, Expression], time: Expression
    ) -> Expression:
        """Return the projected sum of the nonlinear contributions in spectral space."""
        if not self._nonlinear_terms:
            return Constant(0.0)
        contributions = [t.contribution(state, time) for t in self._nonlinear_terms]
        return self._projected(total(contributions))

    def contribution(
        self, term: Term, state: Mapping[str, Expression], time: Expression
    ) -> Expression:
        """Return the projected contribution of one of the equation's terms."""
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
