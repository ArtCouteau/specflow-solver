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
type _Comparison = tuple[str, str, _Tolerances, _Tolerances]


def loosened(before: str, after: str) -> list[str]:
    """Describe each tolerance of a test module that `after` does not keep as tight."""
    old, new = ast.parse(before), ast.parse(after)
    old_constants, new_constants = _constants(old), _constants(new)
    messages: list[str] = []
    for name in old_constants.keys() & new_constants.keys():
        was, now = old_constants[name], new_constants[name]
        if CONSTANT.search(name) and _larger(was, old_constants, now, new_constants):
            messages.append(f"{name}: {ast.unparse(was)} -> {ast.unparse(now)}")
    for first, second in _pairs(_comparisons(old), _comparisons(new)):
        _, _, old_explicit, old_defaults = first
        scope, _, new_explicit, new_defaults = second
        for keyword in sorted(old_explicit.keys() | new_explicit.keys()):
            was = old_explicit.get(keyword, old_defaults.get(keyword))
            now = new_explicit.get(keyword, new_defaults.get(keyword))
            if was is None or now is None or ast.dump(was) == ast.dump(now):
                continue
            if _larger(was, old_constants, now, new_constants):
                change = f"{ast.unparse(was)} -> {ast.unparse(now)}"
                messages.append(f"{keyword} in {scope}: {change}")
    return sorted(set(messages))


def check_message(message: str, staged: Sequence[Path]) -> list[str]:
    """Return why the commit message does not allow the staged changes."""
    refusals: list[str] = []
    for path in staged:
        if path in REFERENCES:
            if _exists(f"HEAD:{path.as_posix()}"):
                refusals.append(f"{path}: published reference data never changes")
        elif path.is_relative_to(DATA):
            if not BENCHMARK_REASON.search(message) and _changed(path):
                refusals.append(f"{path}: needs a line `Benchmark: <reason>`")
        elif (
            path.is_relative_to(TESTS)
            and path.suffix == ".py"
            and not TOLERANCE_REASON.search(message)
            and _changed(path)
        ):
            before = _read(f"HEAD:{path.as_posix()}")
            after = _read(f":{path.as_posix()}")
            refusals.extend(
                f"{path}: {change}, needs a line `Tolerance: <reason>`"
                for change in loosened(before, after)
            )
    return refusals


def _git(*arguments: str) -> str:
    return subprocess.run(
        ["git", *arguments], check=True, capture_output=True, encoding="utf-8"
    ).stdout


def _exists(revision: str) -> bool:
    command = ["git", "cat-file", "-e", revision]
    return subprocess.run(command, check=False, capture_output=True).returncode == 0


def _changed(path: Path) -> bool:
    return _exists(f"HEAD:{path.as_posix()}") and _exists(f":{path.as_posix()}")


def _read(revision: str) -> str:
    return _git("show", revision)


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


def _comparisons(tree: ast.Module) -> list[_Comparison]:
    functions = {
        node.name: _defaults(node)
        for node in tree.body
        if isinstance(node, ast.FunctionDef)
    }
    comparisons: list[_Comparison] = []
    for scope, node in _scoped(tree, ""):
        if isinstance(node, ast.FunctionDef):
            comparisons.append((scope, "def", _defaults(node), {}))
        elif isinstance(node, ast.Call):
            explicit = {
                keyword.arg: keyword.value
                for keyword in node.keywords
                if keyword.arg in KEYWORDS
            }
            name = node.func.id if isinstance(node.func, ast.Name) else ""
            defaults = functions.get(name, {})
            if explicit or defaults:
                others = [kw for kw in node.keywords if kw.arg not in KEYWORDS]
                shape = ast.dump(ast.Call(node.func, node.args, others))
                comparisons.append((scope, shape, explicit, defaults))
    return comparisons


def _identical(first: _Comparison, second: _Comparison) -> bool:
    return first[1] == second[1] and {
        key: ast.dump(value) for key, value in first[2].items()
    } == {key: ast.dump(value) for key, value in second[2].items()}


def _pairs(
    old: list[_Comparison], new: list[_Comparison]
) -> Iterator[tuple[_Comparison, _Comparison]]:
    passes: tuple[Callable[[_Comparison, _Comparison], bool], ...] = (
        _identical,
        lambda first, second: first[1] == second[1],
        lambda first, second: "def" not in (first[1], second[1]),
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
