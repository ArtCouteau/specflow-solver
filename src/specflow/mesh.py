"""The mesh of the periodic domain: its wavenumbers, coordinates and decomposition."""

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import torch

from specflow.numerics.decomposition import Decomposition, SerialDecomposition

COMPLEX_DTYPES = {torch.float32: torch.complex64, torch.float64: torch.complex128}
CPU = torch.device("cpu")


def integer_wavenumbers(
    points: int,
    dimension: int,
    slices: Sequence[slice] | None = None,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Return the integer wavenumbers $n$ of a spectral field, on a first axis."""
    full = torch.arange(points, device=device)
    full = (full + points // 2) % points - points // 2
    axes = (dimension - 1) * [full] + [torch.arange(points // 2 + 1, device=device)]
    if slices is not None:
        axes = [axis[s] for axis, s in zip(axes, slices, strict=True)]
    return torch.stack(torch.meshgrid(*axes, indexing="ij"))


@dataclass(frozen=True, eq=False, init=False)
class Mesh:
    """$N$ equispaced points per direction of the periodic domain $[0, L)^d$."""

    points: int
    length: float
    dimension: int
    decomposition: Decomposition
    dtype: torch.dtype
    device: torch.device
    integer_wavenumbers: torch.Tensor = field(repr=False)
    integer_wavenumbers_squared: torch.Tensor = field(repr=False)
    wavenumbers: torch.Tensor = field(repr=False)
    wavenumbers_squared: torch.Tensor = field(repr=False)
    nyquist_mask: torch.Tensor = field(repr=False)
    parseval_weights: torch.Tensor = field(repr=False)

    def __init__(
        self,
        points: int,
        length: float,
        dimension: int,
        *,
        decomposition: Callable[[int, int], Decomposition] = SerialDecomposition,
        dtype: torch.dtype = torch.float64,
        device: torch.device = CPU,
    ) -> None:
        _validate(points, length, dimension, dtype)
        split = decomposition(points, dimension)
        if (split.points, split.dimension) != (points, dimension):
            raise ValueError(
                f"decomposition of a {split.dimension}D mesh with {split.points} "
                f"points, expected a {dimension}D mesh with {points} points"
            )
        integers = integer_wavenumbers(points, dimension, split.spectral_slices, device)
        nyquist = integers.abs() == points // 2
        wavenumbers = integers.to(dtype).mul_(2 * math.pi / length)
        values = {
            "points": points,
            "length": length,
            "dimension": dimension,
            "decomposition": split,
            "dtype": dtype,
            "device": integers.device,
            "integer_wavenumbers": integers,
            "integer_wavenumbers_squared": _squared_norm(integers),
            "wavenumbers": wavenumbers,
            "wavenumbers_squared": wavenumbers.square().sum(dim=0),
            "nyquist_mask": nyquist.any(dim=0).logical_not_().to(dtype),
            "parseval_weights": _parseval_weights(integers, nyquist, dtype),
        }
        for name, value in values.items():
            object.__setattr__(self, name, value)

    @property
    def complex_dtype(self) -> torch.dtype:
        """The dtype of spectral fields."""
        return COMPLEX_DTYPES[self.dtype]

    @property
    def spacing(self) -> float:
        """The distance between neighbouring mesh points."""
        return self.length / self.points

    @property
    def wavenumber_spacing(self) -> float:
        r"""The spacing $\Delta\kappa = 2 \pi / L$ of the wavenumbers."""
        return 2 * math.pi / self.length

    @property
    def spectral_shape(self) -> tuple[int, ...]:
        """The local shape of the spatial axes of a spectral field."""
        return tuple(s.stop - s.start for s in self.decomposition.spectral_slices)

    @property
    def physical_shape(self) -> tuple[int, ...]:
        """The local shape of the spatial axes of a physical field."""
        return tuple(s.stop - s.start for s in self.decomposition.physical_slices)

    def coordinates(self) -> torch.Tensor:
        """Return the coordinates $x$ of the local mesh points, built at each call."""
        indices = torch.arange(self.points, device=self.device).to(self.dtype)
        axes = [indices[s] for s in self.decomposition.physical_slices]
        grids = torch.meshgrid(*axes, indexing="ij")
        return torch.stack(grids).mul_(self.spacing)


def _validate(points: int, length: float, dimension: int, dtype: torch.dtype) -> None:
    if points < 2 or points % 2:
        raise ValueError(f"points must be even and at least 2, got {points}")
    if not (math.isfinite(length) and length > 0):
        raise ValueError(f"length must be positive and finite, got {length}")
    if dimension not in (1, 2, 3):
        raise ValueError(f"dimension must be 1, 2 or 3, got {dimension}")
    if dtype not in COMPLEX_DTYPES:
        raise ValueError(f"dtype must be float32 or float64, got {dtype}")


def _parseval_weights(
    integers: torch.Tensor, nyquist: torch.Tensor, dtype: torch.dtype
) -> torch.Tensor:
    on_plane = (integers[-1] == 0) | nyquist[-1]
    return 2 - on_plane.to(dtype)


def _squared_norm(integers: torch.Tensor) -> torch.Tensor:
    """Return the exact integers $|n|^2$, summed in place without a copy of $n$."""
    components = integers.unbind(dim=0)
    squared = components[0].square()
    for component in components[1:]:
        squared.addcmul_(component, component)
    return squared
