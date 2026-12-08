"""Initial conditions and exact solutions shared by tests and cases."""

import math
from collections.abc import Mapping

import torch

from specflow.graph.expressions import Input
from specflow.graph.plan import evaluate
from specflow.mesh import Mesh
from specflow.numerics.spectral import Project
from specflow.numerics.shells import ShellWavenumbers
from specflow.physics.spectra import EnergySpectrum


def diffusion_1d_physical(
    mesh: Mesh, amplitudes: Mapping[int, float], diffusivity: float, time: float
) -> torch.Tensor:
    """Return the exact solution of 1D diffusion from a sum of sines."""
    if mesh.dimension != 1:
        raise ValueError(f"1D diffusion needs a 1D mesh, got {mesh.dimension}D")
    position = mesh.coordinates[0]
    solution_physical = torch.zeros_like(position)
    for integer, amplitude in amplitudes.items():
        wavenumber = 2 * math.pi * integer / mesh.length
        decay = math.exp(-diffusivity * wavenumber**2 * time)
        solution_physical.add_(
            torch.sin(wavenumber * position), alpha=amplitude * decay
        )
    return solution_physical


def taylor_green_2d_physical(mesh: Mesh, viscosity: float, time: float) -> torch.Tensor:
    """Return the decaying 2D Taylor-Green vortex."""
    if mesh.dimension != 2:
        raise ValueError(f"2D Taylor-Green needs a 2D mesh, got {mesh.dimension}D")
    wavenumber = 2 * math.pi / mesh.length
    decay = math.exp(-2 * viscosity * wavenumber**2 * time)
    x, y = mesh.coordinates.mul(wavenumber)
    velocity_physical = torch.stack(
        [torch.sin(x) * torch.cos(y), torch.cos(x) * torch.sin(y).neg_()]
    )
    return velocity_physical.mul_(decay)


def taylor_green_3d_physical(mesh: Mesh) -> torch.Tensor:
    """Return the initial 3D Taylor-Green vortex."""
    if mesh.dimension != 3:
        raise ValueError(f"3D Taylor-Green needs a 3D mesh, got {mesh.dimension}D")
    x, y, z = mesh.coordinates.mul(2 * math.pi / mesh.length)
    cos_z = torch.cos(z)
    velocity_physical = torch.zeros_like(mesh.coordinates)
    velocity_physical[0] = torch.sin(x).mul_(torch.cos(y)).mul_(cos_z)
    velocity_physical[1] = torch.cos(x).mul_(torch.sin(y)).mul_(cos_z).neg_()
    return velocity_physical


def random_velocity_spectral(
    mesh: Mesh, spectrum: torch.Tensor, generator: torch.Generator
) -> torch.Tensor:
    """Return a random solenoidal velocity whose energy spectrum is ``spectrum``."""
    count = len(evaluate(ShellWavenumbers(), mesh))
    spectrum = spectrum.to(device=mesh.device, dtype=mesh.dtype)
    if spectrum.shape != (count,):
        raise ValueError(
            f"spectrum has shape {tuple(spectrum.shape)}, expected one value on "
            f"each of the {count} shells"
        )
    if bool((spectrum < 0).any().item()):
        raise ValueError("spectrum has a negative value")
    if float(spectrum[0].item()) != 0:
        raise ValueError(f"spectrum is {spectrum[0].item()} on shell 0, expected 0")
    shape = (mesh.dimension, *mesh.dimension * (mesh.points,))
    noise_physical = torch.randn(
        shape, generator=generator, dtype=mesh.dtype, device=generator.device
    )
    local_physical = noise_physical[(slice(None), *mesh.decomposition.physical_slices)]
    noise_spectral = mesh.decomposition.to_spectral(local_physical.to(mesh.device))
    integers = mesh.integer_wavenumbers
    resolved = (integers.abs() != mesh.points // 2).all(dim=0)
    resolved.logical_and_((integers != 0).any(dim=0))
    velocity_spectral = evaluate(
        Project(Input("noise")), mesh, noise=noise_spectral.mul_(resolved)
    )
    spectrum_expression = EnergySpectrum(Input("velocity"))
    current = evaluate(spectrum_expression, mesh, velocity=velocity_spectral)
    empty = (current == 0).logical_and_(spectrum > 0).cpu()
    starved = [shell for shell in range(count) if bool(empty[shell].item())]
    if starved:
        raise ValueError(f"spectrum is positive on shells without energy: {starved}")
    gains = spectrum.div(current.masked_fill(current == 0, 1.0)).sqrt_()
    squared = integers.square().sum(dim=0).to(mesh.dtype)
    indices = squared.sqrt_().round_().to(torch.int64)
    return velocity_spectral.mul_(gains[indices])
