"""The terms of an equation: the kinds of terms and every term."""

from specflow.terms.advection import (
    Advection,
    AdvectionDivergenceFormScalar,
    AdvectionDivergenceFormVector,
    AdvectionRotationalFormVector,
)
from specflow.terms.base import DiffusiveTerm, LinearTerm, NonlinearTerm, Term
from specflow.terms.diffusion import Diffusion
from specflow.terms.forcing import ForcingOrnsteinUhlenbeck
from specflow.terms.stress_closure import (
    StressClosure,
    StressClosureCarreau,
    StressClosureSmagorinsky,
)

__all__ = [
    "Advection",
    "AdvectionDivergenceFormScalar",
    "AdvectionDivergenceFormVector",
    "AdvectionRotationalFormVector",
    "Diffusion",
    "DiffusiveTerm",
    "ForcingOrnsteinUhlenbeck",
    "LinearTerm",
    "NonlinearTerm",
    "StressClosure",
    "StressClosureCarreau",
    "StressClosureSmagorinsky",
    "Term",
]
