"""Fail on a comment, non-ASCII character or private static method in Python sources."""

import ast
import sys
import tokenize
from collections.abc import Iterator, Sequence
from pathlib import Path

DEFAULT_DIRECTORIES = ("src", "tests", "cases", "scripts")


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
    with tokenize.open(path) as source:
        tree = ast.parse(source.read(), filename=str(path))
    for node in ast.walk(tree):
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
            for line, column, text in comments(path):
                print(f"{path}:{line}:{column + 1}: comment {text!r}")
                found = True
            for line, column, character in non_ascii(path):
                print(f"{path}:{line}:{column + 1}: non-ASCII character {character!r}")
                found = True
            for line, column, name in private_static_methods(path):
                print(f"{path}:{line}:{column + 1}: private static method {name!r}")
                found = True
        except (SyntaxError, tokenize.TokenError) as error:
            print(f"{path}: cannot tokenize: {error}")
            return 2
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
