"""The terms of an equation: the state, the kinds of terms and every term."""

from specflow.terms.advection import Advection, DivergenceAdvection
from specflow.terms.base import LinearTerm, NonlinearTerm, State, StatefulTerm, Term
from specflow.terms.diffusion import Diffusion
from specflow.terms.forcing import OrnsteinUhlenbeckForcing

__all__ = [
    "Advection",
    "Diffusion",
    "DivergenceAdvection",
    "LinearTerm",
    "NonlinearTerm",
    "OrnsteinUhlenbeckForcing",
    "State",
    "StatefulTerm",
    "Term",
]
