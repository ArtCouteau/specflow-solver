from pathlib import Path

import pytest
import torch

from dns_runs import DNSRuns, Runs

HERE = Path(__file__).resolve().parent


@pytest.hookimpl(tryfirst=True)
def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    for item in items:
        if item.path.is_relative_to(HERE):
            item.add_marker(pytest.mark.validation)
            item.add_marker(pytest.mark.gpu)


@pytest.fixture(scope="session")
def cuda() -> torch.device:
    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA device")
    return torch.device("cuda")


@pytest.fixture(scope="session")
def dns(
    cuda: torch.device,
    tmp_path_factory: pytest.TempPathFactory,
    pytestconfig: pytest.Config,
) -> DNSRuns:
    largest_mesh = pytestconfig.getoption("--largest-mesh")
    assert isinstance(largest_mesh, int)
    return DNSRuns(Runs(tmp_path_factory.mktemp("dns")), cuda, largest_mesh)
