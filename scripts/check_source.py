"""Fail on a source that breaks a mechanical rule of the coding standards."""

import ast
import re
import sys
import tokenize
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path

DEFAULT_DIRECTORIES = ("src", "tests", "cases", "scripts")
DOUBLE_BACKTICKS = re.compile(r"``[^`]+``")
FORMULA = re.compile(r"\$[^$]+\$")
TESTS = "tests"
TOLERANCES = ("rtol", "atol", "rel", "abs", "rel_tol", "abs_tol", "tolerance")
TENSOR_COMPARISONS = ("assert_close", "allclose", "isclose", "assert_allclose")


def python_files(paths: Sequence[Path]) -> Iterator[Path]:
    """Yield the Python files of the given files and directories, sorted."""
    for path in paths:
        if path.is_dir():
            yield from sorted(path.rglob("*.py"))
        else:
            yield path


def comments(path: Path) -> Iterator[tuple[int, int, str]]:
    """Yield the line, column and text of each comment token of a file."""
    with tokenize.open(path) as source:
        for token in tokenize.generate_tokens(source.readline):
            if token.type == tokenize.COMMENT:
                yield token.start[0], token.start[1], token.string


def non_ascii(path: Path) -> Iterator[tuple[int, int, str]]:
    """Yield the line, column and character of the first non-ASCII one of each line."""
    with tokenize.open(path) as source:
        for number, line in enumerate(source, start=1):
            for column, character in enumerate(line):
                if not character.isascii():
                    yield number, column, character
                    break


def private_static_methods(path: Path) -> Iterator[tuple[int, int, str]]:
    """Yield the line, column and name of each private static method of a file."""
    for node in ast.walk(_parsed(path)):
        if (
            isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef)
            and node.name.startswith("_")
            and not node.name.endswith("__")
            and any(
                isinstance(decorator, ast.Name) and decorator.id == "staticmethod"
                for decorator in node.decorator_list
            )
        ):
            yield node.lineno, node.col_offset, node.name


def helpers_above(path: Path) -> Iterator[tuple[int, int, str]]:
    """Yield the private functions above a class or a public function of a module."""
    private: list[ast.FunctionDef | ast.AsyncFunctionDef] = []
    for node in _parsed(path).body:
        if isinstance(
            node, ast.FunctionDef | ast.AsyncFunctionDef
        ) and node.name.startswith("_"):
            private.append(node)
        elif isinstance(node, ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef):
            for helper in private:
                yield helper.lineno, helper.col_offset, helper.name
            private.clear()


def undoubled_backticks(path: Path) -> Iterator[tuple[int, int, str]]:
    """Yield the first line of each docstring with a backtick that is not doubled."""
    for line, column, docstring in _docstrings(path):
        if "`" in DOUBLE_BACKTICKS.sub("", docstring):
            yield line, column, docstring.partition("\n")[0]


def bodies_without_formula(path: Path) -> Iterator[tuple[int, int, str]]:
    """Yield the first line of each docstring whose body holds no formula."""
    for line, column, docstring in _docstrings(path):
        first, _, body = docstring.partition("\n")
        if body.strip() and not FORMULA.search(body):
            yield line, column, first


def bare_bounds(path: Path) -> Iterator[tuple[int, int, str]]:
    """Yield the bounds and tolerances of a test that hold a number but zero."""
    if TESTS not in path.parts:
        return
    for node in ast.walk(_parsed(path)):
        for bound in _bounds(node):
            if _holds_a_number(bound):
                yield bound.lineno, bound.col_offset, ast.unparse(bound)


def comparisons_without_tolerances(path: Path) -> Iterator[tuple[int, int, str]]:
    """Yield the tensor comparisons of a test that leave ``rtol`` or ``atol`` out."""
    if TESTS not in path.parts:
        return
    for node in ast.walk(_parsed(path)):
        if isinstance(node, ast.Call) and _called(node) in TENSOR_COMPARISONS:
            given = {keyword.arg for keyword in node.keywords}
            if not given >= {"rtol", "atol"}:
                yield node.lineno, node.col_offset, ast.unparse(node.func)


def zeros_with_a_point(path: Path) -> Iterator[tuple[int, int, str]]:
    """Yield the zero tolerances of a test written ``0.0`` rather than ``0``."""
    if TESTS not in path.parts:
        return
    for node in ast.walk(_parsed(path)):
        for tolerance in _tolerances(node):
            match tolerance:
                case ast.Constant(value=float(value)) if value == 0:
                    yield tolerance.lineno, tolerance.col_offset, str(value)
                case _:
                    pass


CHECKS: tuple[tuple[str, Callable[[Path], Iterator[tuple[int, int, str]]]], ...] = (
    ("comment", comments),
    ("non-ASCII character", non_ascii),
    ("private static method", private_static_methods),
    ("private function above a class or public function", helpers_above),
    ("backtick not doubled in docstring", undoubled_backticks),
    ("docstring body without a formula", bodies_without_formula),
    ("bare number as a bound", bare_bounds),
    ("tensor comparison without rtol and atol", comparisons_without_tolerances),
    ("zero tolerance not written 0", zeros_with_a_point),
)


def main(arguments: Sequence[str]) -> int:
    """Report every violation under the paths; return the exit code."""
    if arguments:
        paths = [Path(argument) for argument in arguments]
    else:
        paths = [Path(name) for name in DEFAULT_DIRECTORIES if Path(name).is_dir()]
    missing = [path for path in paths if not path.exists()]
    for path in missing:
        print(f"{path}: no such file or directory")
    if missing:
        return 2
    found = False
    for path in python_files(paths):
        try:
            for fault, check in CHECKS:
                for line, column, text in check(path):
                    print(f"{path}:{line}:{column + 1}: {fault} {text!r}")
                    found = True
        except (SyntaxError, tokenize.TokenError) as error:
            print(f"{path}: cannot tokenize: {error}")
            return 2
    return 1 if found else 0


def _parsed(path: Path) -> ast.Module:
    with tokenize.open(path) as source:
        return ast.parse(source.read(), filename=str(path))


def _docstrings(path: Path) -> Iterator[tuple[int, int, str]]:
    """Yield the line, column and text of each docstring of a file."""
    for node in ast.walk(_parsed(path)):
        if isinstance(
            node, ast.Module | ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef
        ):
            docstring = ast.get_docstring(node)
            if docstring is not None:
                yield node.body[0].lineno, node.body[0].col_offset, docstring


def _bounds(node: ast.AST) -> Iterator[ast.expr]:
    """Yield the sides of the orderings an assertion holds, or the tolerances given."""
    match node:
        case ast.Assert(test=test):
            for inner in ast.walk(test):
                if isinstance(inner, ast.Compare) and any(
                    isinstance(sign, ast.Lt | ast.LtE | ast.Gt | ast.GtE)
                    for sign in inner.ops
                ):
                    yield from (inner.left, *inner.comparators)
        case _:
            yield from _tolerances(node)


def _tolerances(node: ast.AST) -> Iterator[ast.expr]:
    """Yield the tolerances a call gives or a signature has as defaults."""
    match node:
        case ast.Call(args=arguments, keywords=keywords):
            yield from (word.value for word in keywords if word.arg in TOLERANCES)
            if _called(node) == "approx":
                yield from arguments[1:]
        case ast.arguments():
            positional = [*node.posonlyargs, *node.args]
            trailing = positional[len(positional) - len(node.defaults) :]
            pairs = [
                *zip(trailing, node.defaults, strict=True),
                *zip(node.kwonlyargs, node.kw_defaults, strict=True),
            ]
            for argument, default in pairs:
                if argument.arg in TOLERANCES and default is not None:
                    yield default
        case _:
            pass


def _called(call: ast.Call) -> str:
    match call.func:
        case ast.Name(id=name) | ast.Attribute(attr=name):
            return name
        case _:
            return ""


def _holds_a_number(expression: ast.expr) -> bool:
    """Return whether the arithmetic of a bound holds a number but zero."""
    match expression:
        case ast.Constant(value=int() | float() as number):
            return number != 0
        case ast.UnaryOp(operand=operand):
            return _holds_a_number(operand)
        case ast.BinOp(left=left, op=ast.Pow()):
            return _holds_a_number(left)
        case ast.BinOp(left=left, right=right):
            return _holds_a_number(left) or _holds_a_number(right)
        case ast.Call(func=ast.Name(id="max" | "min" | "float"), args=arguments):
            return any(_holds_a_number(argument) for argument in arguments)
        case _:
            return False


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
