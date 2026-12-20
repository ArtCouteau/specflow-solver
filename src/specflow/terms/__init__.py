"""The terms of an equation and their forms."""

from specflow.terms.advection import (
    Advection,
    AdvectionDivergenceFormScalar,
    AdvectionDivergenceFormVector,
    AdvectionRotationalFormVector,
)
from specflow.terms.base import LinearTerm, NonlinearTerm, Term
from specflow.terms.diffusion import Diffusion
from specflow.terms.drag import Drag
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
    "Drag",
    "ForcingOrnsteinUhlenbeck",
    "LinearTerm",
    "NonlinearTerm",
    "StressClosure",
    "StressClosureCarreau",
    "StressClosureSmagorinsky",
    "Term",
]
