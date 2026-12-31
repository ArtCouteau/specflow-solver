"""Fail a commit that loosens a check without a reason or changes a reference."""

import ast
import re
import subprocess
import sys
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path

TESTS = Path("tests")
DATA = Path("data")
REFERENCES = (DATA / "TGV_Re1250.dat", DATA / "comte_bellot_corrsin.dat")
KEYWORDS = ("rtol", "atol", "rel", "abs", "rel_tol", "abs_tol")
CONSTANT = re.compile(r"TOLERANCE|ROUND_OFF")
TOLERANCE_REASON = re.compile(r"^Tolerance:[ \t]*\S", re.MULTILINE)
BENCHMARK_REASON = re.compile(r"^Benchmark:[ \t]*\S", re.MULTILINE)

type _Tolerances = dict[str, ast.expr]
type _Comparison = tuple[str, str, str, _Tolerances, _Tolerances]


def loosened(before: str, after: str) -> list[str]:
    """Describe each tolerance of a test module that `after` does not keep as tight."""
    return _loosened([before], after)


def check_message(message: str, staged: Sequence[Path]) -> list[str]:
    """Return why the commit message does not allow the staged changes."""
    parents = _parents()
    refusals: list[str] = []
    for path in staged:
        if path in REFERENCES:
            if _introduced(path, parents):
                refusals.append(f"{path}: published reference data never changes")
        elif path.is_relative_to(DATA):
            if (
                not BENCHMARK_REASON.search(message)
                and _blob(f":{path.as_posix()}") is not None
                and _introduced(path, parents)
            ):
                refusals.append(f"{path}: needs a line `Benchmark: <reason>`")
        elif (
            path.is_relative_to(TESTS)
            and path.suffix == ".py"
            and not TOLERANCE_REASON.search(message)
        ):
            refusals.extend(
                f"{path}: {change}, needs a line `Tolerance: <reason>`"
                for change in _staged_loosenings(path, parents)
            )
    return refusals


def _git(*arguments: str) -> str:
    return subprocess.run(
        ["git", *arguments], check=True, capture_output=True, encoding="utf-8"
    ).stdout


def _parents() -> list[str]:
    merge_head = Path(_git("rev-parse", "--git-path", "MERGE_HEAD").strip())
    merged = merge_head.read_text().split() if merge_head.exists() else []
    return ["HEAD", *merged]


def _blob(revision: str) -> str | None:
    command = ["git", "rev-parse", "--quiet", "--verify", revision]
    result = subprocess.run(command, check=False, capture_output=True, text=True)
    return result.stdout.strip() if result.returncode == 0 else None


def _introduced(path: Path, parents: Sequence[str]) -> bool:
    staged = _blob(f":{path.as_posix()}")
    held = [_blob(f"{parent}:{path.as_posix()}") for parent in parents]
    return any(blob is not None for blob in held) and staged not in held


def _staged_loosenings(path: Path, parents: Sequence[str]) -> list[str]:
    if _blob(f":{path.as_posix()}") is None:
        return []
    befores = [
        _git("show", f"{parent}:{path.as_posix()}")
        for parent in parents
        if _blob(f"{parent}:{path.as_posix()}") is not None
    ]
    return _loosened(befores, _git("show", f":{path.as_posix()}"))


def _loosened(befores: Sequence[str], after: str) -> list[str]:
    found: dict[tuple[str, str], list[str]] = {}
    for before in befores:
        for key, change in _changes(ast.parse(before), ast.parse(after)):
            found.setdefault(key, []).append(change)
    return sorted({changes[0] for changes in found.values() if all(changes)})


def _changes(old: ast.Module, new: ast.Module) -> Iterator[tuple[tuple[str, str], str]]:
    old_constants, new_constants = _constants(old), _constants(new)
    for name in old_constants.keys() & new_constants.keys():
        if CONSTANT.search(name):
            was, now = old_constants[name], new_constants[name]
            yield ("", name), _change(name, was, old_constants, now, new_constants)
    after = _comparisons(new)
    positions = {id(second): str(position) for position, second in enumerate(after)}
    for first, second in _pairs(_comparisons(old), list(after)):
        scope, callee, _, explicit, defaults = second
        for keyword in KEYWORDS:
            was = first[3].get(keyword, first[4].get(keyword))
            now = explicit.get(keyword, defaults.get(keyword))
            key = positions[id(second)], keyword
            label = f"{keyword} in {scope}"
            if was is None:
                if now is None:
                    yield key, ""
            elif now is None:
                removed = f"{label}: {ast.unparse(was)} -> default"
                yield key, "" if callee == "def" else removed
            elif ast.dump(was) == ast.dump(now):
                yield key, ""
            else:
                yield key, _change(label, was, old_constants, now, new_constants)


def _change(
    label: str,
    was: ast.expr,
    old_constants: dict[str, ast.expr],
    now: ast.expr,
    new_constants: dict[str, ast.expr],
) -> str:
    if _larger(was, old_constants, now, new_constants):
        return f"{label}: {ast.unparse(was)} -> {ast.unparse(now)}"
    return ""


def _constants(tree: ast.Module) -> dict[str, ast.expr]:
    constants: dict[str, ast.expr] = {}
    for node in tree.body:
        match node:
            case ast.Assign(targets=[ast.Name(id=name)], value=value):
                constants[name] = value
            case ast.AnnAssign(target=ast.Name(id=name), value=ast.expr() as value):
                constants[name] = value
            case _:
                pass
    return constants


def _factors(
    expression: ast.expr, constants: dict[str, ast.expr]
) -> tuple[float, list[str]]:
    match expression:
        case ast.Constant(value=int() | float() as number):
            return float(number), []
        case ast.Name(id=name) if name in constants:
            others = {key: value for key, value in constants.items() if key != name}
            return _factors(constants[name], others)
        case ast.BinOp(left=left, op=ast.Mult() | ast.Div() as operator, right=right):
            number, symbols = _factors(left, constants)
            other, more = _factors(right, constants)
            if isinstance(operator, ast.Mult):
                return number * other, sorted(symbols + more)
            if other != 0:
                return number / other, sorted(symbols + [f"/{term}" for term in more])
        case _:
            pass
    return 1.0, [ast.dump(expression)]


def _larger(
    was: ast.expr,
    old_constants: dict[str, ast.expr],
    now: ast.expr,
    new_constants: dict[str, ast.expr],
) -> bool:
    old_number, old_symbols = _factors(was, old_constants)
    new_number, new_symbols = _factors(now, new_constants)
    if new_number == 0:
        return False
    return new_symbols != old_symbols or new_number > old_number


def _scoped(node: ast.AST, scope: str) -> Iterator[tuple[str, ast.AST]]:
    for child in ast.iter_child_nodes(node):
        inner = scope
        if isinstance(child, ast.FunctionDef | ast.ClassDef):
            inner = f"{scope}.{child.name}" if scope else child.name
        yield inner, child
        yield from _scoped(child, inner)


def _defaults(function: ast.FunctionDef) -> dict[str, ast.expr]:
    arguments = function.args
    positional = [*arguments.posonlyargs, *arguments.args]
    trailing = positional[len(positional) - len(arguments.defaults) :]
    pairs = [
        *zip(trailing, arguments.defaults, strict=True),
        *zip(arguments.kwonlyargs, arguments.kw_defaults, strict=True),
    ]
    return {
        argument.arg: value
        for argument, value in pairs
        if argument.arg in KEYWORDS and value is not None
    }


def _callee(function: ast.expr) -> str:
    match function:
        case ast.Name(id=name) | ast.Attribute(attr=name):
            return name
        case _:
            return ast.dump(function)


def _comparisons(tree: ast.Module) -> list[_Comparison]:
    functions = {
        node.name: _defaults(node)
        for node in tree.body
        if isinstance(node, ast.FunctionDef)
    }
    comparisons: list[_Comparison] = []
    for scope, node in _scoped(tree, ""):
        if isinstance(node, ast.FunctionDef):
            comparisons.append((scope, "def", "", _defaults(node), {}))
        elif isinstance(node, ast.Call):
            explicit = {
                keyword.arg: keyword.value
                for keyword in node.keywords
                if keyword.arg in KEYWORDS
            }
            name = node.func.id if isinstance(node.func, ast.Name) else ""
            others = [kw for kw in node.keywords if kw.arg not in KEYWORDS]
            shape = ast.dump(ast.Call(node.func, node.args, others))
            callee = _callee(node.func)
            defaults = functions.get(name, {})
            comparisons.append((scope, callee, shape, explicit, defaults))
    return comparisons


def _identical(first: _Comparison, second: _Comparison) -> bool:
    return first[2] == second[2] and {
        key: ast.dump(value) for key, value in first[3].items()
    } == {key: ast.dump(value) for key, value in second[3].items()}


def _pairs(
    old: list[_Comparison], new: list[_Comparison]
) -> Iterator[tuple[_Comparison, _Comparison]]:
    passes: tuple[Callable[[_Comparison, _Comparison], bool], ...] = (
        _identical,
        lambda first, second: first[1:3] == second[1:3],
        lambda first, second: (
            first[1] == second[1] and first[3].keys() == second[3].keys()
        ),
        lambda first, second: first[1] == second[1],
    )
    for alike in passes:
        for second in list(new):
            for first in old:
                if first[0] == second[0] and alike(first, second):
                    old.remove(first)
                    new.remove(second)
                    yield first, second
                    break


def main(arguments: Sequence[str]) -> int:
    """Check the message in the given file against the index; return the exit code."""
    message = Path(arguments[0]).read_text(encoding="utf-8")
    names = _git("diff", "--cached", "--name-only", "--no-renames", "-z")
    staged = [Path(name) for name in names.split("\0") if name]
    refusals = check_message(message, staged)
    for refusal in refusals:
        print(refusal)
    return 1 if refusals else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
