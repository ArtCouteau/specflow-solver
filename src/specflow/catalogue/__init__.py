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
from specflow.catalogue.fields import KineticEnergyPhysical, KineticEnergySpectral
from specflow.catalogue.leaves import Constant, Contribution, Time, Variable
from specflow.catalogue.operators import (
    Average,
    Histogram,
    Moments,
    Slice,
    ToPhysical,
    ToSpectral,
)
from specflow.catalogue.replacements import REPLACEMENTS, Replacement
from specflow.catalogue.resolution import Plan, constants, resolve

__all__ = [
    "REPLACEMENTS",
    "Average",
    "Constant",
    "Context",
    "Contribution",
    "Diagnostic",
    "Field",
    "Histogram",
    "KineticEnergyPhysical",
    "KineticEnergySpectral",
    "Moments",
    "Physical",
    "Plan",
    "Profile",
    "Replacement",
    "Scalar",
    "Slice",
    "Spectral",
    "Time",
    "ToPhysical",
    "ToSpectral",
    "Variable",
    "constants",
    "resolve",
]
