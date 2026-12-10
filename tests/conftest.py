import pytest

LARGEST_MESHES = (256, 512)


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--largest-mesh",
        type=int,
        choices=LARGEST_MESHES,
        default=LARGEST_MESHES[-1],
        help="the largest N of the DNS of the validations in tests/validation",
    )
