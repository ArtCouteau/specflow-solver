"""The table of replacements: expressions with a cheaper equal one.

Each replacement returns the cheaper expression equal to the one it is given, or
``None``. Resolution applies the first that matches to each expression once, never to
its result.
"""

from collections.abc import Callable

from specflow.catalogue.base import Diagnostic
from specflow.catalogue.fields import KineticEnergyPhysical, KineticEnergySpectral
from specflow.catalogue.operators import Average

type Replacement = Callable[[Diagnostic], Diagnostic | None]


def parseval_kinetic_energy(expression: Diagnostic) -> Diagnostic | None:
    """Return the average kinetic energy as a Parseval sum, with no transform."""
    match expression:
        case Average(field=KineticEnergyPhysical(velocity=velocity)):
            return Average(KineticEnergySpectral(velocity))
        case _:
            return None


REPLACEMENTS: tuple[Replacement, ...] = (parseval_kinetic_energy,)
