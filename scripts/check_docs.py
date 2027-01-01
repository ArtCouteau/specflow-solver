"""Fail on a dangling ADR citation or link, or on a malformed or overlong ADR."""

import re
import sys
from collections.abc import Iterator
from pathlib import Path

ADR_DIRECTORY = Path("docs/adr")
MAX_ADR_WORDS = 130
CITING_DIRECTORIES = ("src", "tests", "cases", "scripts", "docs")
CITATION = re.compile(r"ADR-(\d{4})")
LINK = re.compile(r"docs/adr/[\w.-]+\.md")


def citing_files() -> Iterator[Path]:
    """Yield the Python and Markdown files that may cite an ADR, sorted."""
    yield from sorted(Path().glob("*.md"))
    for name in CITING_DIRECTORIES:
        directory = Path(name)
        if directory.is_dir():
            yield from sorted(directory.rglob("*.py"))
            yield from sorted(directory.rglob("*.md"))


def dangling(numbers: set[str]) -> Iterator[str]:
    """Yield a message for each citation or link to an ADR that does not exist."""
    for path in citing_files():
        lines = path.read_text(encoding="utf-8").splitlines()
        for line_number, line in enumerate(lines, start=1):
            for match in CITATION.finditer(line):
                if match.group(1) not in numbers:
                    yield f"{path}:{line_number}: no ADR {match.group(0)}"
            for match in LINK.finditer(line):
                if not Path(match.group(0)).is_file():
                    yield f"{path}:{line_number}: no file {match.group(0)}"


def malformed(path: Path) -> Iterator[str]:
    """Yield a message if an ADR does not open on its title or its body is too long."""
    lines = path.read_text(encoding="utf-8").splitlines()
    if not lines or not lines[0].startswith("# "):
        yield f"{path}:1: an ADR starts with its title, with no frontmatter"
        return
    words = sum(len(line.split()) for line in lines[1:])
    if words > MAX_ADR_WORDS:
        yield f"{path}: body of {words} words, over {MAX_ADR_WORDS}"


def main() -> int:
    """Report every dangling citation and malformed ADR; return the exit code."""
    adrs = sorted(ADR_DIRECTORY.glob("*.md"))
    numbers = {path.name[:4] for path in adrs}
    messages = [*dangling(numbers)]
    for path in adrs:
        messages.extend(malformed(path))
    for message in messages:
        print(message)
    return 1 if messages else 0


if __name__ == "__main__":
    sys.exit(main())
