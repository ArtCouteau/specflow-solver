"""The terms of an equation: the state, the kinds of terms and every term."""

from specflow.terms.advection import Advection, AdvectionDivergenceForm
from specflow.terms.base import LinearTerm, NonlinearTerm, State, Term
from specflow.terms.diffusion import Diffusion
from specflow.terms.forcing import ForcingOrnsteinUhlenbeck

__all__ = [
    "Advection",
    "AdvectionDivergenceForm",
    "Diffusion",
    "ForcingOrnsteinUhlenbeck",
    "LinearTerm",
    "NonlinearTerm",
    "State",
    "Term",
]
