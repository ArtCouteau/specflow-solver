"""Forcing of the velocity by an Ornstein-Uhlenbeck process."""

import math
from collections.abc import Mapping
from typing import override

from specflow.graph.expressions import Expression
from specflow.graph.plan import evaluate
from specflow.mesh import Mesh
from specflow.numerics.sparse import (
    ComplexFromPairs,
    RemoveAlong,
    Scatter,
    SparseDirections,
    SparseIndices,
    SparseLocalIndices,
    SparseLocalModes,
    SparsePaired,
    SparsePartners,
    SymmetrizeConjugates,
)
from specflow.physics.stochastic import OrnsteinUhlenbeckProcess
from specflow.terms.base import NonlinearTerm


class ForcingOrnsteinUhlenbeck(NonlinearTerm):
    r"""An Ornstein-Uhlenbeck forcing of the band $\kappa_a < |\kappa| \le \kappa_f$.

    The mesh only sizes the process, and must be the run's.
    """

    def __init__(
        self,
        mesh: Mesh,
        correlation_time: float,
        amplitude: float,
        largest_wavenumber: float,
        seed: int,
        *,
        name: str,
        smallest_wavenumber: float = 0.0,
    ) -> None:
        if mesh.dimension == 1:
            raise ValueError("forcing needs a 2D or 3D mesh, got 1D")
        if not (math.isfinite(amplitude) and amplitude >= 0):
            raise ValueError(
                f"amplitude must be non-negative and finite, got {amplitude}"
            )
        if not (
            math.isfinite(smallest_wavenumber)
            and 0 <= smallest_wavenumber < largest_wavenumber
        ):
            raise ValueError(
                "smallest_wavenumber must be finite and in"
                f" [0, {largest_wavenumber}), got {smallest_wavenumber}"
            )
        self._band = (smallest_wavenumber, largest_wavenumber)
        indices = evaluate(SparseIndices(*self._band), mesh)
        paired = evaluate(SparsePaired(*self._band), mesh)
        self._shape = tuple(indices.shape)
        modes = 2 * indices.shape[-1] - paired.numel()
        deviation = amplitude / math.sqrt(2 * modes * (mesh.dimension - 1))
        self.stochastic_process = OrnsteinUhlenbeckProcess(
            name,
            2 * indices.numel(),
            mesh.dtype,
            seed,
            correlation_time,
            deviation,
        )

    @override
    def contribution(
        self, state: Mapping[str, Expression], time: Expression
    ) -> Expression:
        band = self._band
        coefficients = ComplexFromPairs(self.stochastic_process.capture, self._shape)
        solenoidal = RemoveAlong(coefficients, SparseDirections(*band))
        symmetric = SymmetrizeConjugates(
            solenoidal, SparsePartners(*band), SparsePaired(*band)
        )
        return Scatter(symmetric, SparseLocalModes(*band), SparseLocalIndices(*band))
