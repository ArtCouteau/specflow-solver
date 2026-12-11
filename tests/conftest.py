from typing import Any

import pytest

from case import COMPILE_MODES, set_compile
from specflow.simulation import Simulation

LARGEST_MESHES = (256, 512)


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--largest-mesh",
        type=int,
        choices=LARGEST_MESHES,
        default=LARGEST_MESHES[-1],
        help="the largest N of the DNS of the validations in tests/validation",
    )
    parser.addoption(
        "--compile",
        choices=COMPILE_MODES,
        default="off",
        help="how every simulation of the tests compiles its plans",
    )


@pytest.fixture(autouse=True)
def compile_mode(pytestconfig: pytest.Config, monkeypatch: pytest.MonkeyPatch) -> None:
    mode = pytestconfig.getoption("--compile")
    assert isinstance(mode, str)
    if mode == "off":
        return
    build = Simulation.__init__

    def build_compiled(simulation: Simulation, *args: Any, **kwargs: Any) -> None:
        build(simulation, *args, **kwargs)
        set_compile(simulation, mode)

    monkeypatch.setattr(Simulation, "__init__", build_compiled)
