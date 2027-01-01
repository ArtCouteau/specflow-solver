"""Fail a commit that loosens a check without a reason or changes a reference."""

import ast
import math
import operator
import re
import subprocess
import sys
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

TESTS = Path("tests")
VALIDATION = Path("cases", "validation.py")
DATA = Path("data")
REFERENCES = (DATA / "TGV_Re1250.dat", DATA / "comte_bellot_corrsin.dat")
KEYWORDS = ("rtol", "atol", "rel", "abs", "rel_tol", "abs_tol", "tolerance")
LIBRARY_DEFAULTS = {
    "approx": {"rel": 1e-6, "abs": 1e-12},
    "allclose": {"rtol": 1e-5, "atol": 1e-8},
    "assert_allclose": {"rtol": 1e-7, "atol": 0.0},
    "assert_close": {"rtol": 1e-7, "atol": 1e-7},
    "isclose": {"rel_tol": 1e-9, "abs_tol": 0.0, "rtol": 1e-5, "atol": 1e-8},
}
CONSTANT = re.compile(r"TOLERANCE|ROUND_OFF|SLACK|STANDARD_ERRORS|MAX_ERROR")
OPERATORS: dict[type[ast.operator], Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
}
UNKNOWN_VALUES = (0.0, 1.0, 1e9)
ROUNDING = 1e-9
TOLERANCE_REASON = re.compile(r"^Tolerance:[ \t]*\S", re.MULTILINE)
BENCHMARK_REASON = re.compile(r"^Benchmark:[ \t]*\S", re.MULTILINE)

type _Expressions = Mapping[str, ast.expr]


@dataclass(frozen=True)
class _Comparison:
    """A call, or the definition of a helper, with its tolerances by keyword."""

    scope: str
    callee: str
    shape: str
    tolerances: _Expressions
    defaults: _Expressions
    library: Mapping[str, float]


def loosened(befores: Sequence[str], after: str) -> list[str]:
    """Describe each tolerance ``after`` loosens against every one of ``befores``."""
    found: dict[tuple[str, str], list[str]] = {}
    for before in befores:
        for key, change in _changes(ast.parse(before), ast.parse(after)):
            found.setdefault(key, []).append(change)
    return sorted({changes[0] for changes in found.values() if all(changes)})


def check_message(message: str, staged: Sequence[Path]) -> list[str]:
    """Return why the commit message does not allow the staged changes."""
    parents = _parents()
    refusals: list[str] = []
    for path in staged:
        if path.is_relative_to(DATA) and _introduced(path, parents):
            if path in REFERENCES:
                refusals.append(f"{path}: published reference data never changes")
            elif not BENCHMARK_REASON.search(message):
                refusals.append(f"{path}: needs a line `Benchmark: <reason>`")
        elif (
            (path == VALIDATION or path.is_relative_to(TESTS))
            and path.suffix == ".py"
            and not TOLERANCE_REASON.search(message)
        ):
            refusals.extend(
                f"{path}: {change}, needs a line `Tolerance: <reason>`"
                for change in _staged_loosenings(path, parents)
            )
    return refusals


def main(arguments: Sequence[str]) -> int:
    """Check the message in the given file against the index; return the exit code."""
    message = Path(arguments[0]).read_text(encoding="utf-8")
    names = _git("diff", "--cached", "--name-only", "--no-renames", "-z")
    staged = [Path(name) for name in names.split("\0") if name]
    refusals = check_message(message, staged)
    for refusal in refusals:
        print(refusal)
    return 1 if refusals else 0


def _git(*arguments: str) -> str:
    return subprocess.run(
        ["git", *arguments], check=True, capture_output=True, text=True
    ).stdout


def _parents() -> list[str]:
    merge_head = Path(_git("rev-parse", "--git-path", "MERGE_HEAD").strip())
    merged = merge_head.read_text().split() if merge_head.exists() else []
    return ["HEAD", *merged]


def _blob(commit: str, path: Path) -> str | None:
    revision = f"{commit}:{path.as_posix()}"
    command = ["git", "rev-parse", "--quiet", "--verify", revision]
    result = subprocess.run(command, check=False, capture_output=True, text=True)
    return result.stdout.strip() if result.returncode == 0 else None


def _introduced(path: Path, parents: Sequence[str]) -> bool:
    staged = _blob("", path)
    held = [_blob(parent, path) for parent in parents]
    return any(blob is not None for blob in held) and staged not in held


def _staged_loosenings(path: Path, parents: Sequence[str]) -> list[str]:
    staged = _blob("", path)
    if staged is None:
        return []
    held = [_blob(parent, path) for parent in parents]
    befores = [_git("show", blob) for blob in held if blob is not None]
    return loosened(befores, _git("show", staged))


def _changes(old: ast.Module, new: ast.Module) -> Iterator[tuple[tuple[str, str], str]]:
    old_constants, new_constants = _assignments(old.body), _assignments(new.body)
    for name in old_constants.keys() & new_constants.keys():
        if CONSTANT.search(name):
            was = _resolved(old_constants[name], old_constants)
            now = _resolved(new_constants[name], new_constants)
            yield ("", name), _change(name, was, now)
    after = _comparisons(new)
    positions = {id(second): str(position) for position, second in enumerate(after)}
    for first, second in _pairs(_comparisons(old), list(after)):
        for keyword in KEYWORDS:
            was = first.tolerances.get(keyword, first.defaults.get(keyword))
            now = second.tolerances.get(keyword, second.defaults.get(keyword))
            key = positions[id(second)], keyword
            label = f"{keyword} in {second.scope}"
            if was is None or now is None:
                change = _added_or_removed(label, keyword, first, second, new_constants)
                yield key, change
            elif ast.dump(was) == ast.dump(now):
                yield key, ""
            else:
                was = _resolved(was, old_constants)
                now = _resolved(now, new_constants)
                yield key, _change(label, was, now)


def _change(label: str, was: ast.expr, now: ast.expr) -> str:
    if _larger(was, now):
        return f"{label}: {ast.unparse(was)} -> {ast.unparse(now)}"
    return ""


def _added_or_removed(
    label: str,
    keyword: str,
    first: _Comparison,
    second: _Comparison,
    constants: _Expressions,
) -> str:
    if first.callee == "def":
        return ""
    was = first.tolerances.get(keyword, first.defaults.get(keyword))
    if was is not None:
        return f"{label}: {ast.unparse(was)} -> default"
    now = second.tolerances.get(keyword)
    default = first.library.get(keyword, 0.0)
    if now is None or not _larger(ast.Constant(default), _resolved(now, constants)):
        return ""
    return f"{label}: default -> {ast.unparse(now)}"


def _assignments(statements: Iterable[ast.AST]) -> dict[str, ast.expr]:
    values: dict[str, ast.expr] = {}
    for statement in statements:
        match statement:
            case ast.Assign(targets=[ast.Name(id=name)], value=value):
                values[name] = value
            case ast.AnnAssign(target=ast.Name(id=name), value=ast.expr() as value):
                values[name] = value
            case _:
                pass
    return values


def _resolved(expression: ast.expr, values: _Expressions) -> ast.expr:
    """Replace the names in the arithmetic of an expression by their values."""
    match expression:
        case ast.Name(id=name) if name in values:
            others = {key: value for key, value in values.items() if key != name}
            return _resolved(values[name], others)
        case ast.UnaryOp(op=sign, operand=operand):
            return ast.UnaryOp(sign, _resolved(operand, values))
        case ast.BinOp(left=left, op=sign, right=right):
            return ast.BinOp(_resolved(left, values), sign, _resolved(right, values))
        case ast.Call(func=ast.Name(id="max" | "min") as function, args=arguments):
            resolved = [_resolved(argument, values) for argument in arguments]
            return ast.Call(function, resolved, expression.keywords)
        case _:
            return expression


def _value(expression: ast.expr, unknown: float) -> float:
    """Evaluate an expression, every part known only at run time being ``unknown``."""
    match expression:
        case ast.Constant(value=int() | float() as number):
            return float(number)
        case ast.UnaryOp(op=ast.USub(), operand=operand):
            return -_value(operand, unknown)
        case ast.BinOp(left=left, op=sign, right=right) if type(sign) in OPERATORS:
            first, second = _value(left, unknown), _value(right, unknown)
            try:
                return OPERATORS[type(sign)](first, second)
            except ArithmeticError:
                return math.inf
        case ast.Call(
            func=ast.Name(id="max" | "min" as name), args=[_, _, *_] as terms
        ):
            values = [_value(term, unknown) for term in terms]
            return max(values) if name == "max" else min(values)
        case _:
            return unknown


def _larger(was: ast.expr, now: ast.expr) -> bool:
    """Return whether a tolerance grows for some value of its unknown parts."""
    return any(
        _value(now, unknown) > (1 + ROUNDING) * _value(was, unknown)
        for unknown in UNKNOWN_VALUES
    )


def _scoped(
    node: ast.AST, scope: str, function: ast.FunctionDef | None
) -> Iterator[tuple[str, ast.FunctionDef | None, ast.AST]]:
    for child in ast.iter_child_nodes(node):
        inner, enclosing = scope, function
        if isinstance(child, ast.FunctionDef | ast.ClassDef):
            inner = f"{scope}.{child.name}" if scope else child.name
        if isinstance(child, ast.FunctionDef):
            enclosing = child
        yield inner, enclosing, child
        yield from _scoped(child, inner, enclosing)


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


def _library_defaults(call: ast.Call, defined: Collection[str]) -> dict[str, float]:
    """Return the defaults of a library's comparison, none if the file defines it."""
    if isinstance(call.func, ast.Name) and call.func.id in defined:
        return {}
    callee = _callee(call.func)
    defaults = LIBRARY_DEFAULTS.get(callee, {})
    given = {keyword.arg for keyword in call.keywords}
    if callee == "approx" and "abs" in given:
        return {**defaults, "rel": 0.0}
    return dict(defaults)


def _local_values(function: ast.FunctionDef | None, line: int) -> dict[str, ast.expr]:
    """Return the last value given to each name of a function before a line."""
    if function is None:
        return {}
    statements = [node for node in ast.walk(function) if isinstance(node, ast.stmt)]
    earlier = [node for node in statements if node.lineno < line]
    earlier.sort(key=lambda node: node.lineno)
    return _defaults(function) | _assignments(earlier)


def _comparisons(tree: ast.Module) -> list[_Comparison]:
    """Return each call and helper, only the tolerance constants left as names."""
    functions = {
        node.name: _defaults(node)
        for node in tree.body
        if isinstance(node, ast.FunctionDef)
    }
    others = {
        name: value
        for name, value in _assignments(tree.body).items()
        if not CONSTANT.search(name)
    }
    nodes = list(ast.walk(tree))
    defined = {node.name for node in nodes if isinstance(node, ast.FunctionDef)}
    defined |= _assignments(nodes).keys()
    comparisons: list[_Comparison] = []
    for scope, function, node in _scoped(tree, "", None):
        if isinstance(node, ast.FunctionDef):
            comparisons.append(_Comparison(scope, "def", "", _defaults(node), {}, {}))
        elif isinstance(node, ast.Call):
            explicit = [kw for kw in node.keywords if kw.arg in KEYWORDS]
            values = others | _local_values(function, node.lineno) if explicit else {}
            tolerances = {
                keyword.arg: _resolved(keyword.value, values)
                for keyword in explicit
                if keyword.arg is not None
            }
            name = node.func.id if isinstance(node.func, ast.Name) else ""
            rest = [kw for kw in node.keywords if kw.arg not in KEYWORDS]
            shape = ast.dump(ast.Call(node.func, node.args, rest))
            callee, defaults = _callee(node.func), functions.get(name, {})
            library = _library_defaults(node, defined)
            comparisons.append(
                _Comparison(scope, callee, shape, tolerances, defaults, library)
            )
    return comparisons


def _identical(first: _Comparison, second: _Comparison) -> bool:
    return first.shape == second.shape and {
        key: ast.dump(value) for key, value in first.tolerances.items()
    } == {key: ast.dump(value) for key, value in second.tolerances.items()}


def _pairs(
    old: list[_Comparison], new: list[_Comparison]
) -> Iterator[tuple[_Comparison, _Comparison]]:
    passes: tuple[Callable[[_Comparison, _Comparison], bool], ...] = (
        _identical,
        lambda first, second: first.shape == second.shape,
        lambda first, second: first.tolerances.keys() == second.tolerances.keys(),
        lambda _first, _second: True,
    )
    for alike in passes:
        for second in list(new):
            for first in old:
                if (
                    first.scope == second.scope
                    and first.callee == second.callee
                    and alike(first, second)
                ):
                    old.remove(first)
                    new.remove(second)
                    yield first, second
                    break


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
