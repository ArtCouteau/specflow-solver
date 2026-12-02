"""The catalogue of diagnostic expressions a case composes its outputs from."""

from specflow.catalogue.base import (
    Context,
    Diagnostic,
    Field,
    Physical,
    Profile,
    Scalar,
    Spectral,
)
from specflow.catalogue.fields import (
    BudgetSpectral,
    KineticEnergyPhysical,
    KineticEnergySpectral,
)
from specflow.catalogue.leaves import Constant, Contribution, Time, Variable
from specflow.catalogue.operators import (
    Average,
    Flux,
    Spectrum,
    ToPhysical,
    ToSpectral,
)
from specflow.catalogue.replacements import REPLACEMENTS, Replacement
from specflow.catalogue.resolution import Plan, constants, resolve

__all__ = [
    "REPLACEMENTS",
    "Average",
    "BudgetSpectral",
    "Constant",
    "Context",
    "Contribution",
    "Diagnostic",
    "Field",
    "Flux",
    "KineticEnergyPhysical",
    "KineticEnergySpectral",
    "Physical",
    "Plan",
    "Profile",
    "Replacement",
    "Scalar",
    "Spectral",
    "Spectrum",
    "Time",
    "ToPhysical",
    "ToSpectral",
    "Variable",
    "constants",
    "resolve",
]
