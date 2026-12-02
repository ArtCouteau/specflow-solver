"""The table of replacements: expressions with a cheaper equal one.

Each replacement returns the cheaper expression equal to the one it is given over
the equations of the simulation, or ``None``. Resolution applies the first that
matches to each expression once, never to its result.
"""

from collections.abc import Callable, Sequence

from specflow.catalogue.base import Diagnostic
from specflow.catalogue.fields import (
    BudgetSpectral,
    DissipationPhysical,
    EnstrophyPhysical,
    EnstrophySpectral,
    FluctuationKineticEnergyPhysical,
    FluctuationKineticEnergySpectral,
    InjectionRatePhysical,
    KineticEnergyPhysical,
    KineticEnergySpectral,
    PseudoDissipationPhysical,
    PseudoDissipationSpectral,
    ScalarDissipationPhysical,
    ScalarDissipationSpectral,
)
from specflow.catalogue.leaves import Variable
from specflow.catalogue.operators import Average
from specflow.equation import Equation

type Replacement = Callable[[Diagnostic, Sequence[Equation]], Diagnostic | None]


def parseval_kinetic_energy(
    expression: Diagnostic, equations: Sequence[Equation]
) -> Diagnostic | None:
    """Return the average kinetic energy as a Parseval sum, with no transform."""
    match expression:
        case Average(field=KineticEnergyPhysical(velocity=velocity)):
            return Average(KineticEnergySpectral(velocity))
        case _:
            return None


def parseval_fluctuation_kinetic_energy(
    expression: Diagnostic, equations: Sequence[Equation]
) -> Diagnostic | None:
    """Return the average kinetic energy of the fluctuation as a Parseval sum."""
    match expression:
        case Average(field=FluctuationKineticEnergyPhysical(velocity=velocity)):
            return Average(FluctuationKineticEnergySpectral(velocity))
        case _:
            return None


def parseval_pseudo_dissipation(
    expression: Diagnostic, equations: Sequence[Equation]
) -> Diagnostic | None:
    """Return the average pseudo-dissipation as a Parseval sum."""
    match expression:
        case Average(
            field=PseudoDissipationPhysical(velocity=velocity, viscosity=viscosity)
        ):
            return Average(PseudoDissipationSpectral(velocity, viscosity))
        case _:
            return None


def parseval_enstrophy(
    expression: Diagnostic, equations: Sequence[Equation]
) -> Diagnostic | None:
    """Return the average enstrophy as a Parseval sum."""
    match expression:
        case Average(field=EnstrophyPhysical(velocity=velocity)):
            return Average(EnstrophySpectral(velocity))
        case _:
            return None


def parseval_injection_rate(
    expression: Diagnostic, equations: Sequence[Equation]
) -> Diagnostic | None:
    """Return the average injection rate of a contribution as a Parseval sum."""
    match expression:
        case Average(
            field=InjectionRatePhysical(velocity=velocity, contribution=contribution)
        ):
            return Average(BudgetSpectral(velocity, contribution))
        case _:
            return None


def dissipation_as_pseudo_dissipation(
    expression: Diagnostic, equations: Sequence[Equation]
) -> Diagnostic | None:
    r"""Return the average dissipation as the Parseval average pseudo-dissipation.

    Applied only to a variable whose equation has a projection, which makes it
    divergence-free: $2 \langle S_{ij} S_{ij} \rangle = \langle \partial_j u_i \,
    \partial_j u_i \rangle + \langle (\partial_i u_i)^2 \rangle$, with the
    derivatives on the wavenumbers the projection is built on.
    """
    match expression:
        case Average(
            field=DissipationPhysical(
                velocity=Variable(name=name) as velocity, viscosity=viscosity
            )
        ) if any(
            equation.variable == name and equation.projection is not None
            for equation in equations
        ):
            return Average(PseudoDissipationSpectral(velocity, viscosity))
        case _:
            return None


def parseval_scalar_dissipation(
    expression: Diagnostic, equations: Sequence[Equation]
) -> Diagnostic | None:
    """Return the average scalar dissipation as a Parseval sum."""
    match expression:
        case Average(
            field=ScalarDissipationPhysical(scalar=scalar, diffusivity=diffusivity)
        ):
            return Average(ScalarDissipationSpectral(scalar, diffusivity))
        case _:
            return None


REPLACEMENTS: tuple[Replacement, ...] = (
    parseval_kinetic_energy,
    parseval_fluctuation_kinetic_energy,
    parseval_pseudo_dissipation,
    parseval_enstrophy,
    parseval_injection_rate,
    dissipation_as_pseudo_dissipation,
    parseval_scalar_dissipation,
)
