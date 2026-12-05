r"""Energy and budget spectra of spectral fields, binned into shells.

A spectrum is a density in $\kappa$ on the last axis of the ``Shells`` of a mesh, so
that its sum over the shells times $\Delta\kappa$ is the mean it splits; it keeps the
leading axes.
"""

import torch

from specflow.numerics.shells import Shells


def energy_spectrum(shells: Shells, velocity_spectral: torch.Tensor) -> torch.Tensor:
    r"""Return the energy spectrum $E(\kappa_m)$, of $\tfrac12 |\hat u_i|^2$."""
    mesh = shells.mesh
    density_spectral = velocity_spectral.abs().square_().sum(dim=-mesh.dimension - 1)
    return _shell_sum(shells, density_spectral.mul_(mesh.parseval_weights).mul_(0.5))


def budget_spectrum(
    shells: Shells, velocity_spectral: torch.Tensor, field_spectral: torch.Tensor
) -> torch.Tensor:
    r"""Return the budget spectrum $B(\kappa_m)$ of a contribution $c$.

    $c$ is ``field_spectral``. It splits $\mathrm{Re}(\hat u_i^* \hat c_i)$, so that
    its shell integral is the contribution's share of the rate of change of the
    kinetic energy.
    """
    mesh = shells.mesh
    product_spectral = torch.mul(velocity_spectral.conj(), field_spectral)
    density_spectral = product_spectral.real.sum(dim=-mesh.dimension - 1)
    return _shell_sum(shells, density_spectral.mul_(mesh.parseval_weights))


def _shell_sum(shells: Shells, density_spectral: torch.Tensor) -> torch.Tensor:
    totals = shells.mesh.decomposition.binned_sum(
        density_spectral, shells.indices, len(shells.wavenumbers)
    )
    return totals.div_(shells.width)
