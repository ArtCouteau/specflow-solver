"""Ready-made sets of requests of the time series, each under fixed dataset names."""

from collections.abc import Mapping

from specflow.graph.expressions import Expression
from specflow.graph.requests import Request, component_coordinate
from specflow.graph.with_attributes import WithAttributes
from specflow.mesh import Mesh
from specflow.numerics.distributions import (
    histogram,
    raw_moments,
    standardized_moments,
)
from specflow.numerics.shells import WAVENUMBER
from specflow.numerics.spectral import ToPhysical, plane
from specflow.physics.energetics import (
    DissipationPhysical,
    DissipationRate,
    Enstrophy,
    EnstrophyPhysical,
    EnstrophyRate,
    FluctuationKineticEnergy,
    Helicity,
    KineticEnergy,
    KineticEnergyRate,
)
from specflow.physics.kinematics import (
    CFLNumber,
    DiffusionNumber,
    LongitudinalDerivativesPhysical,
    StrainRateTensorPhysical,
    VorticitySpectral,
)
from specflow.physics.scales import (
    IntegralLength,
    KolmogorovLength,
    KolmogorovTime,
    LargeEddyTime,
    Resolution,
    TaylorMicroscale,
    TaylorReynoldsNumber,
)
from specflow.physics.spectra import BudgetSpectrum, EnergySpectrum

type Requests = dict[str, Expression | WithAttributes | Request]


def energetics(
    mesh: Mesh, velocity: Expression, viscosity: float, tendency: Expression
) -> Requests:
    """Return the energy, enstrophy, their rates, and the helicity in 3D."""
    requests: Requests = {
        "kinetic_energy": KineticEnergy(velocity),
        "dissipation_rate": DissipationRate(velocity, viscosity),
        "enstrophy": Enstrophy(velocity),
        "kinetic_energy_rate": KineticEnergyRate(velocity, tendency),
        "enstrophy_rate": EnstrophyRate(velocity, tendency),
    }
    if mesh.dimension == 3:
        requests["helicity"] = Helicity(velocity)
    return requests


def scales(
    velocity: Expression, viscosity: float, dealiasing_radius: float
) -> Requests:
    r"""Return the scales of isotropic turbulence, with $\kappa_\text{max} \eta$."""
    energy = FluctuationKineticEnergy(velocity)
    dissipation = DissipationRate(velocity, viscosity)
    spectrum = EnergySpectrum(velocity)
    return {
        "taylor_microscale": TaylorMicroscale(energy, dissipation, viscosity),
        "taylor_reynolds_number": TaylorReynoldsNumber(energy, dissipation, viscosity),
        "kolmogorov_length": KolmogorovLength(dissipation, viscosity),
        "kolmogorov_time": KolmogorovTime(dissipation, viscosity),
        "integral_length": IntegralLength(spectrum),
        "large_eddy_time": LargeEddyTime(spectrum),
        "resolution": Resolution(dissipation, viscosity, dealiasing_radius),
    }


def time_stepping(
    velocity: Expression, diffusivity: Expression, time_step: Expression
) -> Requests:
    """Return the time step, and the CFL and diffusion numbers it gives."""
    return {
        "time_step": Request(time_step, "$\\Delta t$"),
        "cfl_number": CFLNumber(velocity, time_step),
        "diffusion_number": DiffusionNumber(diffusivity, time_step),
    }


def _budget_label(contribution: str) -> str:
    """Return the label of the budget spectrum of a named contribution."""
    escaped = contribution.replace("_", r"\_")
    return rf"$B_{{\mathrm{{{escaped}}}}}(\kappa)$"


def spectra(velocity: Expression, contributions: Mapping[str, Expression]) -> Requests:
    """Return the energy spectrum and the budget spectrum of each contribution."""
    budgets: Requests = {
        f"{name}_budget_spectrum": Request(
            BudgetSpectrum(velocity, contribution),
            _budget_label(name),
            (WAVENUMBER,),
        )
        for name, contribution in contributions.items()
    }
    return {"energy_spectrum": EnergySpectrum(velocity), **budgets}


def derivative_statistics(
    mesh: Mesh, velocity: Expression, bound: float = 20.0, bins: int = 200
) -> Requests:
    """Return the moments of the longitudinal derivatives and their histogram."""
    derivatives_physical = LongitudinalDerivativesPhysical(velocity)
    components = (component_coordinate(mesh.dimension),)
    moments = raw_moments(
        derivatives_physical, r"$\langle (\partial_i u_i)^p \rangle$", components
    )
    return {
        "longitudinal_derivative_moments": moments,
        "longitudinal_derivative_standardized_moments": standardized_moments(
            moments.expression, r"$M_p(\partial_i u_i)$", components
        ),
        "longitudinal_derivative_counts": histogram(
            derivatives_physical,
            bound,
            bins,
            "longitudinal_derivative",
            r"$\partial_i u_i$",
            components,
        ),
    }


def planes(velocity: Expression, viscosity: float) -> Requests:
    """Return the planes of the velocity, vorticity, dissipation and enstrophy."""
    vorticity_physical = ToPhysical(VorticitySpectral(velocity))
    strain_physical = StrainRateTensorPhysical(velocity)
    return {
        "velocity_plane": plane(ToPhysical(velocity), "$u_i$", vector=True),
        "vorticity_plane": plane(vorticity_physical, r"$\omega_i$", vector=True),
        "dissipation_plane": plane(
            DissipationPhysical(strain_physical, viscosity), r"$\varepsilon$"
        ),
        "enstrophy_plane": plane(EnstrophyPhysical(vorticity_physical), r"$\Omega$"),
    }
