"""Logging switch of the library."""

import logging
from pathlib import Path

FORMAT = "%(name)s: %(message)s"
CONSOLE_NAME = "specflow.console"
FILE_NAME = "specflow.file"


def configure_logging(level: int = logging.INFO, file: Path | None = None) -> None:
    """Attach specflow's handlers and format to the `specflow` logger.

    The logger stops propagating to the root logger, so no record is printed
    twice. Calling it again replaces the handlers it attached, so none is
    duplicated.

    Args:
        level: Level of the `specflow` logger.
        file: Optional file that receives the log records as well.
    """
    logger = logging.getLogger("specflow")
    for handler in list(logger.handlers):
        if handler.get_name() in (CONSOLE_NAME, FILE_NAME):
            logger.removeHandler(handler)
            handler.close()
    logger.setLevel(level)
    logger.propagate = False
    formatter = logging.Formatter(FORMAT)
    console = logging.StreamHandler()
    console.set_name(CONSOLE_NAME)
    console.setFormatter(formatter)
    logger.addHandler(console)
    if file is not None:
        file_handler = logging.FileHandler(file)
        file_handler.set_name(FILE_NAME)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
