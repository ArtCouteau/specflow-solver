"""The anisotropy of Reynolds-stress tensors."""

from dataclasses import dataclass
from typing import override

import torch

from specflow.graph.expressions import Expression, Operation
from specflow.mesh import Mesh
from specflow.numerics.components import symmetric_pairs


@dataclass(frozen=True)
class BarycentricWeights(Operation):
    r"""The barycentric weights of a Reynolds-stress tensor, on a leading axis.

    With $b_{ij} = R_{ij} / R_{kk} - \delta_{ij} / 3$ and its eigenvalues
    $\lambda_1 \ge \lambda_2 \ge \lambda_3$ (Banerjee et al. 2007), the weights
    are $C_1 = \lambda_1 - \lambda_2$ (one-component limit),
    $C_2 = 2 (\lambda_2 - \lambda_3)$ (two-component limit) and
    $C_3 = 3 \lambda_3 + 1$ (isotropic limit), which sum to 1. They are 0
    where $R_{kk}$ is round-off beside its largest value.

    The components $R_{ij}$ at the ``symmetric_pairs`` sit on axis 0 and every
    later axis is broadcast: $(6,)$ gives $(3,)$ and $(6, \text{shells})$ gives
    $(3, \text{shells})$. 3D only.

    Meant for window means (ADR-0014); the weights carry no standard error.
    The weights times the energy are the energies of the one-component,
    two-component and isotropic parts, legacy Specflow's $\tfrac12 \gamma$,
    $\beta$ and $\tfrac32 \alpha$ in the eigenframe.
    """

    reynolds_stress: Expression

    @override
    def compute(self, mesh: Mesh, reynolds_stress: torch.Tensor) -> torch.Tensor:
        positions = torch.empty(3, 3, dtype=torch.long, device=reynolds_stress.device)
        for position, (i, j) in enumerate(symmetric_pairs(3)):
            positions[i, j] = positions[j, i] = position
        stress = reynolds_stress[positions].movedim((0, 1), (-2, -1))
        trace = torch.diagonal(stress, dim1=-2, dim2=-1).sum(-1)
        empty = trace <= torch.finfo(trace.dtype).eps * trace.amax()
        anisotropy = stress / trace.masked_fill(empty, 1)[..., None, None]
        anisotropy -= torch.eye(3, dtype=stress.dtype, device=stress.device) / 3
        smallest, middle, largest = torch.linalg.eigvalsh(anisotropy).unbind(-1)
        weights = torch.stack(
            [largest - middle, 2 * (middle - smallest), 3 * smallest + 1]
        )
        return weights.masked_fill_(empty, 0)
