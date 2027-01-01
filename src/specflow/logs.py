"""Logging switch of the library."""

import logging
import time
from collections.abc import Collection, Iterable, Sequence
from typing import override

logger = logging.getLogger("specflow")

HANDLER_NAME = "specflow.console"
YELLOW = "\x1b[33m"
RED = "\x1b[31m"
RESET = "\x1b[0m"


def duration(seconds: float) -> str:
    """Return a duration as ``h:mm:ss``, the seconds rounded down."""
    hours, remainder = divmod(int(seconds), 3600)
    minutes, whole = divmod(remainder, 60)
    return f"{hours}:{minutes:02d}:{whole:02d}"


class ElapsedFormatter(logging.Formatter):
    """Prefix each record with the time elapsed since creation, as ``h:mm:ss``."""

    def __init__(self, *, colour: bool) -> None:
        super().__init__()
        self.colour = colour
        self.start = time.monotonic()

    @override
    def format(self, record: logging.LogRecord) -> str:
        prefix = f"{duration(time.monotonic() - self.start)}  "
        indent = " " * len(prefix)
        if record.levelno >= logging.WARNING:
            label = record.levelname
            if self.colour:
                colour = RED if record.levelno >= logging.ERROR else YELLOW
                label = f"{colour}{label}{RESET}"
            prefix += f"{label} "
        first, *rest = super().format(record).split("\n")
        body = "\n".join([first, *(indent + line for line in rest)])
        return f"{prefix}{body}\n"


def configure_logging(level: int = logging.INFO) -> None:
    """Attach specflow's handler and formatter to the ``specflow`` logger."""
    for handler in list(logger.handlers):
        if handler.get_name() == HANDLER_NAME:
            logger.removeHandler(handler)
            handler.close()
    logger.setLevel(level)
    logger.propagate = False
    console = logging.StreamHandler()
    console.set_name(HANDLER_NAME)
    console.setFormatter(ElapsedFormatter(colour=console.stream.isatty()))
    logger.addHandler(console)


def table(
    header: Sequence[str], rows: Iterable[Sequence[str]], *, right: Collection[int] = ()
) -> str:
    """Return a header, a dashed rule and the rows, ``right`` columns right-aligned."""
    body = [tuple(row) for row in rows]
    widths = [
        max(len(line[column]) for line in (tuple(header), *body))
        for column in range(len(header))
    ]
    rule = tuple("-" * width for width in widths)
    return "\n".join(
        "  ".join(
            cell.rjust(width) if column in right else cell.ljust(width)
            for column, (cell, width) in enumerate(zip(line, widths, strict=False))
        ).rstrip()
        for line in (tuple(header), rule, *body)
    )


def log_window_statistics(
    start: float,
    end: float,
    rows: Iterable[tuple[str, float, float | None]],
) -> None:
    """Log the (quantity, mean, standard error) rows of a window in time."""
    cells = [
        (name, f"{mean:.5g}", "" if error is None else f"{error:.2g}")
        for name, mean, error in rows
    ]
    header = ("quantity", "mean", "standard error")
    sentence = f"Statistics of the window from t = {start:.6g} to t = {end:.6g}:"
    logger.info(f"{sentence}\n{table(header, cells, right=(1, 2))}")
