"""State the effect of the working tree or of pushed commits on every case's results."""

import argparse
import math
import os
import re
import runpy
import subprocess
import sys
import tempfile
from collections.abc import Generator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, replace
from enum import IntEnum
from functools import partial
from pathlib import Path
from typing import Any, NoReturn

import h5py
import numpy as np
import numpy.typing as npt
import torch

from specflow.outputs import Diagnostics, Outputs
from specflow.simulation import Simulation

REPOSITORY = Path(__file__).resolve().parents[1]
NOT_CASES = ("validation",)
RESULT_PATHS = ("src", "cases", "uv.lock")
DECLARATION = re.compile(r"Results: (?:(identical|round-off)|(changed), *\S.*?)\s*")
SHORTENED_NAME = "shortened.h5"
PERTURBATION = 2.2e-16
NOISE_SEEDS = (1, 2)
ROUND_OFF_FACTOR = 100


class Effect(IntEnum):
    """The effect of a change on results, from the smallest to the largest."""

    IDENTICAL = 0
    ROUND_OFF = 1
    CHANGED = 2


@dataclass(frozen=True)
class ShortRun:
    """A case on its smallest valid mesh, for a duration of 10 to 25 time steps."""

    case: str
    points: int
    duration: float


@dataclass(frozen=True)
class Difference:
    """The largest absolute difference of a dataset, infinite if it is missing."""

    dataset: str
    distance: float
    noise: float
    effect: Effect


SHORT_RUNS = (
    ShortRun("decaying_hit", 16, 0.025),
    ShortRun("decaying_hit_smagorinsky", 16, 0.025),
    ShortRun("forced_2d_turbulence", 128, 0.05),
    ShortRun("forced_hit", 16, 0.2),
    ShortRun("forced_hit_carreau", 16, 0.2),
    ShortRun("forced_hit_smagorinsky", 16, 0.2),
    ShortRun("taylor_green_3d", 16, 0.45),
)


def run_shortened(
    short_run: ShortRun, tree: Path, output: Path, noise_seed: int | None
) -> None:
    """Run a case of a source tree in its own process, on one thread of the CPU."""
    command = [sys.executable, str(Path(__file__).resolve()), "--short-run"]
    command += [short_run.case, str(short_run.points), str(short_run.duration)]
    command += [str(output), "" if noise_seed is None else str(noise_seed)]
    environment = {
        **os.environ,
        "PYTHONPATH": str(tree / "src"),
        "CUDA_VISIBLE_DEVICES": "",
        "OMP_NUM_THREADS": "1",
    }
    completed = subprocess.run(
        command,
        cwd=tree,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )
    if completed.returncode != 0:
        raise RuntimeError(f"{short_run.case} failed in {tree}:\n{completed.stderr}")


def compare(before: Path, after: Path, noisy: Sequence[Path]) -> list[Difference]:
    """Compare each dataset of ``before``, with the noise of the ``noisy`` runs."""
    reference, other = _read_results(before), _read_results(after)
    perturbed = [_read_results(path) for path in noisy]
    differences: list[Difference] = []
    for name, value in reference.items():
        noise = max(
            PERTURBATION * _magnitude(value),
            *(_distance(value, results.get(name)) for results in perturbed),
            0.0,
        )
        distance = _distance(value, other.get(name))
        if _identical(value, other.get(name)):
            effect = Effect.IDENTICAL
        elif distance <= ROUND_OFF_FACTOR * noise:
            effect = Effect.ROUND_OFF
        else:
            effect = Effect.CHANGED
        differences.append(Difference(name, distance, noise, effect))
    return differences


def declared_effect(base: str, head: str) -> Effect:
    """Return the largest effect declared by the commits of ``head`` not in ``base``."""
    log = _git("log", "-z", "--format=%h%n%B", f"{base}..{head}")
    declared = [Effect.IDENTICAL]
    for entry in filter(None, log.split("\0")):
        commit, _, message = entry.partition("\n")
        for line in message.splitlines():
            if not line.startswith("Results:"):
                continue
            match = DECLARATION.fullmatch(line)
            if match is None:
                raise ValueError(
                    f"commit {commit}: '{line}' is not 'Results: identical', "
                    "'Results: round-off' or 'Results: changed, <reason>'"
                )
            word = match[1] or match[2]
            declared.append(Effect[word.upper().replace("-", "_")])
    return max(declared)


def main() -> None:
    """Print the effect on each case, or run the single shortened case asked for."""
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--base", help="the commit to compare the working tree with")
    mode.add_argument(
        "--pre-push",
        action="store_true",
        help="fail if the pushed commits change results more than they declare",
    )
    mode.add_argument("--short-run", nargs=5, help=argparse.SUPPRESS)
    arguments = parser.parse_args()
    if arguments.short_run is not None:
        case, points, duration, output, seed = arguments.short_run
        _run_case(
            ShortRun(case, int(points), float(duration)),
            Path(output),
            int(seed) if seed else None,
        )
        return
    if arguments.pre_push:
        _check_push()
    else:
        _measure(arguments.base, None)


def _check_push() -> None:
    """Compare the effect of the range given by pre-commit with its declarations."""
    head = os.environ.get("PRE_COMMIT_TO_REF")
    base = None if head is None else _pushed_base(head)
    if head is None or base is None:
        print("no commit of the remote to compare with: results not measured")
        return
    try:
        declared = declared_effect(base, head)
    except ValueError as error:
        sys.exit(str(error))
    since = _git("rev-parse", "--short", base).strip()
    if not _git("diff", "--name-only", base, head, "--", *RESULT_PATHS):
        paths = ", ".join(RESULT_PATHS)
        print(f"no change to {paths} since {since}: results not measured")
        return
    print(f"since {since}, declared {_word(declared)}", flush=True)
    measured = _measure(base, head)
    larger = [
        f"{case}: measured {_word(effect)}, declared {_word(declared)}"
        for case, effect in measured.items()
        if effect > declared
    ]
    if larger:
        sys.exit("\n".join(["results change more than declared:", *larger]))
    largest = max(measured.values())
    if largest < declared:
        print(
            f"passed: the measured effect, {_word(largest)}, is smaller than "
            f"the declared one, {_word(declared)}"
        )


def _pushed_base(head: str) -> str | None:
    """Return the remote's commit of the branch, else the closest one on the remote."""
    remote = os.environ["PRE_COMMIT_REMOTE_NAME"]
    branch = os.environ["PRE_COMMIT_REMOTE_BRANCH"].removeprefix("refs/heads/")
    if _git("for-each-ref", f"refs/remotes/{remote}/{branch}"):
        return os.environ["PRE_COMMIT_FROM_REF"]
    new = _git(
        "rev-list", "--first-parent", head, "--not", f"--remotes={remote}"
    ).split()
    if not new:
        return head
    parents = _git("rev-list", "--parents", "--max-count=1", new[-1]).split()[1:]
    return parents[0] if parents else None


def _measure(base: str, head: str | None) -> dict[str, Effect]:
    """Print the effect on each case from ``base`` to ``head`` or the working tree."""
    with (
        tempfile.TemporaryDirectory() as temporary,
        _checked_out(base, Path(temporary) / "base") as before,
        (
            nullcontext(REPOSITORY)
            if head is None
            else _checked_out(head, Path(temporary) / "head")
        ) as after,
        ThreadPoolExecutor(os.cpu_count()) as pool,
    ):
        known = {short_run.case for short_run in SHORT_RUNS}
        unknown = _cases(after) - known
        if unknown:
            sys.exit(f"no shortened run in SHORT_RUNS for {', '.join(sorted(unknown))}")
        compared = pool.map(
            partial(_compare_case, before=before, after=after, outputs=Path(temporary)),
            SHORT_RUNS,
        )
        effects: dict[str, Effect] = {}
        for short_run, (effect, description) in zip(SHORT_RUNS, compared, strict=True):
            effects[short_run.case] = effect
            print(f"{short_run.case}: {description}", flush=True)
        for case in sorted(_cases(before) - known):
            effects[case] = Effect.CHANGED
            print(f"{case}: changed, missing case")
    return effects


def _run_case(short_run: ShortRun, output: Path, noise_seed: int | None) -> NoReturn:
    """Launch the case of the current directory, whose run ends the process."""
    source = Path(sys.modules[Simulation.__module__].__file__ or "").resolve()
    if not source.is_relative_to(Path.cwd().resolve()):
        raise RuntimeError(f"specflow is imported from {source}, not from {Path.cwd()}")
    _shorten_runs(short_run.duration, output, noise_seed)
    script = Path("cases", f"{short_run.case}.py")
    sys.argv = [str(script), str(short_run.points), "--output", str(output)]
    runpy.run_path(str(script), run_name="__main__")
    raise RuntimeError(f"{script} ran no simulation")


def _shorten_runs(duration: float, output: Path, noise_seed: int | None) -> None:
    """Make a simulation stop after ``duration``, write its end and exit."""
    run = Simulation.run

    def shortened(
        self: Simulation,
        initial: Mapping[str, torch.Tensor],
        end: float,
        outputs: Outputs,
        start: float = 0.0,
    ) -> NoReturn:
        end = min(end, start + duration)
        diagnostics = [
            replace(requested, interval=end)
            for requested in outputs.outputs
            if isinstance(requested, Diagnostics)
        ]
        if noise_seed is not None:
            _perturb_steps(self, noise_seed)
        limiter_values = _record_limiters(self)
        final = run(
            self,
            initial,
            end,
            Outputs(outputs.path, outputs.run_info, diagnostics),
            start,
        )
        with h5py.File(output / SHORTENED_NAME, "w-") as file:
            for variable in self.state.variables:
                file[f"state/{variable}"] = final[variable].numpy()
            for name, values in limiter_values.items():
                file[f"limiters/{name}"] = np.array(values)
        sys.exit()

    Simulation.run = shortened


def _perturb_steps(simulation: Simulation, seed: int) -> None:
    step = simulation.integrator.step
    generator = torch.Generator().manual_seed(seed)

    def perturbed(
        values: Mapping[str, torch.Tensor], time_step: float, time: float
    ) -> dict[str, torch.Tensor]:
        stepped = step(values, time_step, time)
        for variable in simulation.state.variables:
            value = stepped[variable]
            noise = torch.randn(value.shape, generator=generator, dtype=torch.float64)
            stepped[variable] = value * (1 + PERTURBATION * noise)
        return stepped

    simulation.integrator.step = perturbed


def _record_limiters(simulation: Simulation) -> dict[str, list[float]]:
    """Return the value of each limiter by name, filled at every step of the run."""
    integrator = simulation.integrator
    propose = integrator.propose_time_step
    recorded: dict[str, list[float]] = {
        limiter.name: [] for limiter in integrator.limiters
    }

    def recording(values: Mapping[str, torch.Tensor]) -> float:
        proposed = propose(values)
        for name, limit in integrator.limits.items():
            recorded[name].append(limit.value)
        return proposed

    integrator.propose_time_step = recording
    return recorded


@contextmanager
def _checked_out(commit: str, tree: Path) -> Generator[Path]:
    git = ["git", "-C", str(REPOSITORY), "worktree"]
    subprocess.run([*git, "add", "--quiet", "--detach", str(tree), commit], check=True)
    try:
        yield tree
    finally:
        subprocess.run([*git, "remove", "--force", str(tree)], check=True)


def _git(*arguments: str) -> str:
    command = ["git", "-C", str(REPOSITORY), *arguments]
    return subprocess.run(command, capture_output=True, text=True, check=True).stdout


def _cases(tree: Path) -> set[str]:
    return {path.stem for path in (tree / "cases").glob("*.py")} - {*NOT_CASES}


def _compare_case(
    short_run: ShortRun, before: Path, after: Path, outputs: Path
) -> tuple[Effect, str]:
    """Run a case in both trees, with its noise if it differs, and state its effect."""
    case = short_run.case
    if case not in _cases(before):
        return Effect.IDENTICAL, "new case, not compared"
    if case not in _cases(after):
        return Effect.CHANGED, "changed, missing case"
    old, new = outputs / f"{case}_before", outputs / f"{case}_after"
    run_shortened(short_run, before, old, None)
    run_shortened(short_run, after, new, None)
    differences = compare(old, new, [])
    if any(difference.effect for difference in differences):
        noisy = [outputs / f"{case}_noise_{seed}" for seed in NOISE_SEEDS]
        for seed, path in zip(NOISE_SEEDS, noisy, strict=True):
            run_shortened(short_run, before, path, seed)
        differences = compare(old, new, noisy)
    added = sorted(_read_results(new).keys() - _read_results(old).keys())
    listed = f"; new: {', '.join(added)}" if added else ""
    effect = max(difference.effect for difference in differences)
    return effect, f"{_describe(differences)}{listed}"


def _describe(differences: Sequence[Difference]) -> str:
    worst = max(differences, key=lambda each: (each.effect, _noise_ratio(each)))
    effect = _word(worst.effect)
    if worst.effect is Effect.IDENTICAL:
        return effect
    if math.isinf(worst.distance):
        return f"{effect}, {worst.dataset} is missing or of another shape or type"
    return f"{effect}, {worst.dataset} by {_noise_ratio(worst):.3g} times its noise"


def _word(effect: Effect) -> str:
    return effect.name.lower().replace("_", "-")


def _noise_ratio(difference: Difference) -> float:
    if difference.distance == 0:
        return 0.0
    if difference.noise == 0:
        return math.inf
    return difference.distance / difference.noise


def _read_results(directory: Path) -> dict[str, npt.NDArray[Any]]:
    """Return the datasets and group attributes of a run, the commit left out."""
    results: dict[str, npt.NDArray[Any]] = {}
    for path in sorted(directory.rglob("*.h5")):
        with h5py.File(path, "r") as file:
            entries = _read_group(file)
        prefix = path.relative_to(directory)
        results |= {f"{prefix}{name}": value for name, value in entries.items()}
    return results


def _read_group(group: h5py.Group) -> dict[str, npt.NDArray[Any]]:
    path = (group.name or "").rstrip("/")
    entries: dict[str, npt.NDArray[Any]] = {
        f"{path}/{name}": np.asarray(value)
        for name, value in group.attrs.items()
        if name != "commit"
    }
    for name, child in group.items():
        if isinstance(child, h5py.Group):
            entries |= _read_group(child)
        elif isinstance(child, h5py.Dataset) and name != "commit":
            entries[f"{path}/{name}"] = np.asarray(child[()])
    return entries


def _is_number(value: npt.NDArray[Any]) -> bool:
    return value.dtype.kind in "iufc"


def _identical(value: npt.NDArray[Any], other: npt.NDArray[Any] | None) -> bool:
    return (
        other is not None
        and value.dtype == other.dtype
        and value.shape == other.shape
        and value.tobytes() == other.tobytes()
    )


def _magnitude(value: npt.NDArray[Any]) -> float:
    return float(np.max(np.abs(value), initial=0)) if _is_number(value) else 0.0


def _distance(value: npt.NDArray[Any], other: npt.NDArray[Any] | None) -> float:
    """Return the largest absolute difference, infinite between unlike datasets."""
    if _identical(value, other):
        return 0.0
    if other is None or value.shape != other.shape:
        return math.inf
    if not (_is_number(value) and _is_number(other)):
        return math.inf
    return _magnitude(value.astype(np.complex128) - other.astype(np.complex128))


if __name__ == "__main__":
    main()
