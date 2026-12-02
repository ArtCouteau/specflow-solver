"""The fields of the catalogue, each taking the variable it derives from."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import override

import torch

from specflow.catalogue.base import Context, Diagnostic, Field, Physical, Spectral
from specflow.catalogue.leaves import Constant
from specflow.catalogue.operators import ToPhysical
from specflow.mesh import Mesh
from specflow.processing import diagnostics


@dataclass(frozen=True)
class KineticEnergyPhysical(Field[Physical]):
    r"""The kinetic energy $\tfrac12 u_i u_i$ at the mesh points."""

    velocity: Field[Spectral]

    @property
    @override
    def space(self) -> type[Physical]:
        return Physical

    @property
    @override
    def inputs(self) -> tuple[Diagnostic, ...]:
        return (ToPhysical(self.velocity),)

    @override
    def compute(self, inputs: Sequence[torch.Tensor], context: Context) -> torch.Tensor:
        component_axis = -context.mesh.dimension - 1
        return inputs[0].square().sum(dim=component_axis).mul_(0.5)


@dataclass(frozen=True)
class KineticEnergySpectral(Field[Spectral]):
    r"""The kinetic energy per mode, $\tfrac12 |\hat u_i|^2$."""

    velocity: Field[Spectral]

    @property
    @override
    def space(self) -> type[Spectral]:
        return Spectral

    @property
    @override
    def inputs(self) -> tuple[Diagnostic, ...]:
        return (self.velocity,)

    @override
    def compute(self, inputs: Sequence[torch.Tensor], context: Context) -> torch.Tensor:
        component_axis = -context.mesh.dimension - 1
        return inputs[0].abs().square_().sum(dim=component_axis).mul_(0.5)


@dataclass(frozen=True)
class BudgetSpectral(Field[Spectral]):
    r"""The budget per mode $\mathrm{Re}(\hat u_i^* \hat c_i)$ of a contribution $c$.

    Its average is the contribution's share of the rate of change of the kinetic
    energy, and its spectrum the contribution's budget spectrum.
    """

    velocity: Field[Spectral]
    contribution: Field[Spectral]

    @property
    @override
    def space(self) -> type[Spectral]:
        return Spectral

    @property
    @override
    def inputs(self) -> tuple[Diagnostic, ...]:
        return (self.velocity, self.contribution)

    @override
    def compute(self, inputs: Sequence[torch.Tensor], context: Context) -> torch.Tensor:
        component_axis = -context.mesh.dimension - 1
        product_spectral = torch.mul(inputs[0].conj(), inputs[1])
        return product_spectral.real.sum(dim=component_axis)


@dataclass(frozen=True)
class FluctuationKineticEnergyPhysical(Field[Physical]):
    r"""The kinetic energy of the fluctuation, $\tfrac12 u'_i u'_i$, at mesh points."""

    velocity: Field[Spectral]

    @property
    @override
    def space(self) -> type[Physical]:
        return Physical

    @property
    @override
    def inputs(self) -> tuple[Diagnostic, ...]:
        return (ToPhysical(self.velocity),)

    @override
    def compute(self, inputs: Sequence[torch.Tensor], context: Context) -> torch.Tensor:
        mesh = context.mesh
        d = mesh.dimension
        velocity_physical = inputs[0]
        mean = mesh.decomposition.sum(velocity_physical).div_(mesh.points**d)
        fluctuation_physical = velocity_physical - mean.reshape(*mean.shape, *d * (1,))
        return fluctuation_physical.square_().sum(dim=-d - 1).mul_(0.5)


@dataclass(frozen=True)
class FluctuationKineticEnergySpectral(Field[Spectral]):
    r"""The kinetic energy of the fluctuation per mode, $\tfrac12 |\hat u_i|^2$.

    It vanishes on the mean mode.
    """

    velocity: Field[Spectral]

    @property
    @override
    def space(self) -> type[Spectral]:
        return Spectral

    @property
    @override
    def inputs(self) -> tuple[Diagnostic, ...]:
        return (self.velocity,)

    @override
    def compute(self, inputs: Sequence[torch.Tensor], context: Context) -> torch.Tensor:
        mesh = context.mesh
        squares_spectral = inputs[0].abs().square_().sum(dim=-mesh.dimension - 1)
        return squares_spectral.mul_(mesh.wavenumbers_squared != 0).mul_(0.5)


@dataclass(frozen=True)
class GradientPhysical(Field[Physical]):
    r"""The gradient $\partial_j f_i$ of a field at the mesh points.

    $j$ is the last component axis.
    """

    field: Field[Spectral]

    @property
    @override
    def space(self) -> type[Physical]:
        return Physical

    @property
    @override
    def inputs(self) -> tuple[Diagnostic, ...]:
        return (self.field,)

    @override
    def compute(self, inputs: Sequence[torch.Tensor], context: Context) -> torch.Tensor:
        mesh = context.mesh
        return mesh.decomposition.to_physical(mesh.gradient(inputs[0]))


@dataclass(frozen=True)
class DissipationPhysical(Field[Physical]):
    r"""The dissipation $2 \nu S_{ij} S_{ij}$ at the mesh points.

    $S_{ij} = \tfrac12 (\partial_j u_i + \partial_i u_j)$ is the strain rate.
    """

    velocity: Field[Spectral]
    viscosity: Constant

    @property
    @override
    def space(self) -> type[Physical]:
        return Physical

    @property
    @override
    def inputs(self) -> tuple[Diagnostic, ...]:
        return (GradientPhysical(self.velocity), self.viscosity)

    @override
    def compute(self, inputs: Sequence[torch.Tensor], context: Context) -> torch.Tensor:
        gradient_physical, viscosity = inputs
        d = context.mesh.dimension
        component_dims = (-d - 2, -d - 1)
        twice_strain_physical = gradient_physical + gradient_physical.transpose(
            *component_dims
        )
        squares_physical = twice_strain_physical.square_().sum(dim=component_dims)
        return squares_physical.mul_(viscosity).mul_(0.5)


@dataclass(frozen=True)
class PseudoDissipationPhysical(Field[Physical]):
    r"""The pseudo-dissipation at the mesh points.

    It is $\nu \, \partial_j u_i \, \partial_j u_i$.
    """

    velocity: Field[Spectral]
    viscosity: Constant

    @property
    @override
    def space(self) -> type[Physical]:
        return Physical

    @property
    @override
    def inputs(self) -> tuple[Diagnostic, ...]:
        return (GradientPhysical(self.velocity), self.viscosity)

    @override
    def compute(self, inputs: Sequence[torch.Tensor], context: Context) -> torch.Tensor:
        gradient_physical, viscosity = inputs
        d = context.mesh.dimension
        squares_physical = gradient_physical.square().sum(dim=(-d - 2, -d - 1))
        return squares_physical.mul_(viscosity)


@dataclass(frozen=True)
class PseudoDissipationSpectral(Field[Spectral]):
    r"""The pseudo-dissipation per mode, $\nu |\widehat{\partial_j u_i}|^2$."""

    velocity: Field[Spectral]
    viscosity: Constant

    @property
    @override
    def space(self) -> type[Spectral]:
        return Spectral

    @property
    @override
    def inputs(self) -> tuple[Diagnostic, ...]:
        return (self.velocity, self.viscosity)

    @override
    def compute(self, inputs: Sequence[torch.Tensor], context: Context) -> torch.Tensor:
        velocity_spectral, viscosity = inputs
        mesh = context.mesh
        d = mesh.dimension
        gradient_spectral = mesh.gradient(velocity_spectral)
        squares_spectral = gradient_spectral.abs().square_().sum(dim=(-d - 2, -d - 1))
        return squares_spectral.mul_(viscosity)


@dataclass(frozen=True)
class VorticityPhysical(Field[Physical]):
    r"""The vorticity $\omega$ at the mesh points, a scalar in 2D, a vector in 3D."""

    velocity: Field[Spectral]

    @property
    @override
    def space(self) -> type[Physical]:
        return Physical

    @property
    @override
    def inputs(self) -> tuple[Diagnostic, ...]:
        return (self.velocity,)

    @override
    def compute(self, inputs: Sequence[torch.Tensor], context: Context) -> torch.Tensor:
        mesh = context.mesh
        return mesh.decomposition.to_physical(_vorticity_spectral(mesh, inputs[0]))


@dataclass(frozen=True)
class EnstrophyPhysical(Field[Physical]):
    r"""The enstrophy $\tfrac12 \omega^2$ at the mesh points, in 2D or 3D."""

    velocity: Field[Spectral]

    @property
    @override
    def space(self) -> type[Physical]:
        return Physical

    @property
    @override
    def inputs(self) -> tuple[Diagnostic, ...]:
        return (VorticityPhysical(self.velocity),)

    @override
    def compute(self, inputs: Sequence[torch.Tensor], context: Context) -> torch.Tensor:
        return _half_square_physical(context.mesh, inputs[0])


@dataclass(frozen=True)
class EnstrophySpectral(Field[Spectral]):
    r"""The enstrophy per mode, $\tfrac12 |\hat\omega|^2$, in 2D or 3D."""

    velocity: Field[Spectral]

    @property
    @override
    def space(self) -> type[Spectral]:
        return Spectral

    @property
    @override
    def inputs(self) -> tuple[Diagnostic, ...]:
        return (self.velocity,)

    @override
    def compute(self, inputs: Sequence[torch.Tensor], context: Context) -> torch.Tensor:
        mesh = context.mesh
        return _half_square_magnitude_spectral(
            mesh, _vorticity_spectral(mesh, inputs[0])
        )


@dataclass(frozen=True)
class InjectionRatePhysical(Field[Physical]):
    r"""The injection rate $u_i f_i$ of a contribution $f_i$ at the mesh points."""

    velocity: Field[Spectral]
    contribution: Field[Spectral]

    @property
    @override
    def space(self) -> type[Physical]:
        return Physical

    @property
    @override
    def inputs(self) -> tuple[Diagnostic, ...]:
        return (ToPhysical(self.velocity), ToPhysical(self.contribution))

    @override
    def compute(self, inputs: Sequence[torch.Tensor], context: Context) -> torch.Tensor:
        component_axis = -context.mesh.dimension - 1
        return torch.mul(inputs[0], inputs[1]).sum(dim=component_axis)


@dataclass(frozen=True)
class DivergencePhysical(Field[Physical]):
    r"""The divergence $\partial_i u_i$ at the mesh points."""

    velocity: Field[Spectral]

    @property
    @override
    def space(self) -> type[Physical]:
        return Physical

    @property
    @override
    def inputs(self) -> tuple[Diagnostic, ...]:
        return (self.velocity,)

    @override
    def compute(self, inputs: Sequence[torch.Tensor], context: Context) -> torch.Tensor:
        mesh = context.mesh
        return mesh.decomposition.to_physical(mesh.divergence(inputs[0]))


@dataclass(frozen=True)
class LongitudinalDerivativesPhysical(Field[Physical]):
    r"""The longitudinal derivatives $\partial_i u_i$, unsummed, at the mesh points.

    The component axis holds one derivative per component.
    """

    velocity: Field[Spectral]

    @property
    @override
    def space(self) -> type[Physical]:
        return Physical

    @property
    @override
    def inputs(self) -> tuple[Diagnostic, ...]:
        return (self.velocity,)

    @override
    def compute(self, inputs: Sequence[torch.Tensor], context: Context) -> torch.Tensor:
        return diagnostics.longitudinal_derivatives(context.mesh, inputs[0])


@dataclass(frozen=True)
class TransverseDerivativesPhysical(Field[Physical]):
    r"""The transverse derivatives $\partial_j u_i$, $i \ne j$, at the mesh points.

    The pairs lie on one component axis of size $d (d - 1)$, in row-major order of
    $(i, j)$.
    """

    velocity: Field[Spectral]

    @property
    @override
    def space(self) -> type[Physical]:
        return Physical

    @property
    @override
    def inputs(self) -> tuple[Diagnostic, ...]:
        return (self.velocity,)

    @override
    def compute(self, inputs: Sequence[torch.Tensor], context: Context) -> torch.Tensor:
        return diagnostics.transverse_derivatives(context.mesh, inputs[0])


@dataclass(frozen=True)
class ScalarDissipationPhysical(Field[Physical]):
    r"""The scalar dissipation $\chi = 2 D \, \partial_j \theta \, \partial_j \theta$.

    It is at the mesh points, for a scalar $\theta$ of diffusivity $D$; its average is
    the rate at which diffusion lowers the scalar variance.
    """

    scalar: Field[Spectral]
    diffusivity: Constant

    @property
    @override
    def space(self) -> type[Physical]:
        return Physical

    @property
    @override
    def inputs(self) -> tuple[Diagnostic, ...]:
        return (GradientPhysical(self.scalar), self.diffusivity)

    @override
    def compute(self, inputs: Sequence[torch.Tensor], context: Context) -> torch.Tensor:
        gradient_physical, diffusivity = inputs
        component_axis = -context.mesh.dimension - 1
        squares_physical = gradient_physical.square().sum(dim=component_axis)
        return squares_physical.mul_(diffusivity).mul_(2)


@dataclass(frozen=True)
class ScalarDissipationSpectral(Field[Spectral]):
    r"""The scalar dissipation per mode, $2 D |\widehat{\partial_j \theta}|^2$."""

    scalar: Field[Spectral]
    diffusivity: Constant

    @property
    @override
    def space(self) -> type[Spectral]:
        return Spectral

    @property
    @override
    def inputs(self) -> tuple[Diagnostic, ...]:
        return (self.scalar, self.diffusivity)

    @override
    def compute(self, inputs: Sequence[torch.Tensor], context: Context) -> torch.Tensor:
        scalar_spectral, diffusivity = inputs
        mesh = context.mesh
        component_axis = -mesh.dimension - 1
        gradient_spectral = mesh.gradient(scalar_spectral)
        squares_spectral = gradient_spectral.abs().square_().sum(dim=component_axis)
        return squares_spectral.mul_(diffusivity).mul_(2)


@dataclass(frozen=True)
class ScalarVarianceSpectral(Field[Spectral]):
    r"""The scalar variance per mode, $|\hat\theta|^2$, zero on the mean mode.

    Its average is the variance $\langle \theta'^2 \rangle$, and its spectrum the
    scalar's spectrum.
    """

    scalar: Field[Spectral]

    @property
    @override
    def space(self) -> type[Spectral]:
        return Spectral

    @property
    @override
    def inputs(self) -> tuple[Diagnostic, ...]:
        return (self.scalar,)

    @override
    def compute(self, inputs: Sequence[torch.Tensor], context: Context) -> torch.Tensor:
        fluctuating = context.mesh.wavenumbers_squared != 0
        return inputs[0].abs().square_().mul_(fluctuating)


def _vorticity_spectral(mesh: Mesh, velocity_spectral: torch.Tensor) -> torch.Tensor:
    if mesh.dimension == 2:
        return mesh.curl_2d(velocity_spectral)
    if mesh.dimension == 3:
        return mesh.curl_3d(velocity_spectral)
    raise ValueError(f"the vorticity needs a 2D or 3D mesh, got {mesh.dimension}D")


def _half_square_physical(mesh: Mesh, vorticity_physical: torch.Tensor) -> torch.Tensor:
    squares_physical = vorticity_physical.square()
    if mesh.dimension == 3:
        squares_physical = squares_physical.sum(dim=-4)
    return squares_physical.mul_(0.5)


def _half_square_magnitude_spectral(
    mesh: Mesh, vorticity_spectral: torch.Tensor
) -> torch.Tensor:
    squares_spectral = vorticity_spectral.abs().square_()
    if mesh.dimension == 3:
        squares_spectral = squares_spectral.sum(dim=-4)
    return squares_spectral.mul_(0.5)
