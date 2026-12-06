"""The inputs a run binds by name, anew at each evaluation of a plan.

A ``State`` holds the tensor of each variable, by name.
"""

from collections.abc import Mapping

import torch

type State = Mapping[str, torch.Tensor]
