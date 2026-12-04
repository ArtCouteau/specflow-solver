from collections.abc import Callable

import pytest
import torch

from specflow.processing import operators

type AddFunction = Callable[[Callable[..., torch.Tensor]], None]


@pytest.fixture
def add_function(monkeypatch: pytest.MonkeyPatch) -> AddFunction:
    def add(function: Callable[..., torch.Tensor]) -> None:
        monkeypatch.setattr(function, "__module__", operators.__name__)
        monkeypatch.setattr(operators, function.__name__, function, raising=False)

    return add
