from pathlib import Path

import h5py
import torch

RESUMES = "resumes/"
ROUND_OFF = 1e-12


def read_file(path: Path) -> dict[str, torch.Tensor]:
    entries: dict[str, torch.Tensor] = {}

    def collect(name: str, item: object) -> None:
        if isinstance(item, h5py.Dataset) and not name.startswith(RESUMES):
            entries[name] = torch.as_tensor(item[()])

    with h5py.File(path, "r") as file:
        file.visititems(collect)
    return entries


def assert_same_output(
    output: Path, expected: Path, round_off: tuple[str, ...] = ()
) -> None:
    files = sorted(path.relative_to(output) for path in output.rglob("*.h5"))
    assert files == sorted(
        path.relative_to(expected) for path in expected.rglob("*.h5")
    )
    for name in files:
        written, whole = read_file(output / name), read_file(expected / name)
        assert whole.keys() <= written.keys(), name
        for key, tensor in whole.items():
            if key in round_off:
                bound = ROUND_OFF * tensor.abs().max().item()
                torch.testing.assert_close(
                    written[key], tensor, rtol=ROUND_OFF, atol=bound
                )
            else:
                assert torch.equal(written[key], tensor), (name, key)


def read_rows(path: Path) -> torch.Tensor:
    rows = [
        [float(value) for value in line.split()]
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.startswith("#")
    ]
    return torch.tensor(rows, dtype=torch.float64)


def read_columns(path: Path) -> dict[str, torch.Tensor]:
    names = path.read_text(encoding="utf-8").splitlines()[3].split()[1:]
    rows = read_rows(path)
    return {name: rows[:, index] for index, name in enumerate(names)}
