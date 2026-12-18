import io
import logging
import math
import re
import sys
from collections.abc import Iterator
from typing import override

import pytest
import torch

from specflow.graph.expressions import Capture
from specflow.graph.plan import Plan, evaluate
from specflow.logs import configure_logging, log_window_statistics, logger, table
from specflow.mesh import Mesh


class Terminal(io.StringIO):
    @override
    def isatty(self) -> bool:
        return True


@pytest.fixture(autouse=True)
def restore_logger() -> Iterator[None]:
    handlers, level, propagate = list(logger.handlers), logger.level, logger.propagate
    yield
    logger.handlers[:] = handlers
    logger.setLevel(level)
    logger.propagate = propagate


def test_records_are_prefixed_with_the_elapsed_time(
    capsys: pytest.CaptureFixture[str],
) -> None:
    configure_logging()
    logger.info("Hello")
    logger.warning("Careful")
    lines = capsys.readouterr().err.split("\n")
    assert re.fullmatch(r"\d:\d\d:\d\d  Hello", lines[0])
    assert lines[1] == ""
    assert re.fullmatch(r"\d:\d\d:\d\d  WARNING Careful", lines[2])
    assert lines[3] == ""


def test_later_lines_are_indented_under_the_message(
    capsys: pytest.CaptureFixture[str],
) -> None:
    configure_logging()
    logger.info("First\nsecond\nthird")
    first, second, third, blank = capsys.readouterr().err.split("\n")[:4]
    assert first.endswith("  First")
    indent = len(first) - len("First")
    assert second == " " * indent + "second"
    assert third == " " * indent + "third"
    assert blank == ""


def test_the_level_is_coloured_on_a_terminal_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    terminal = Terminal()
    monkeypatch.setattr(sys, "stderr", terminal)
    configure_logging()
    logger.warning("Careful")
    logger.error("Broken")
    written = terminal.getvalue()
    assert "\x1b[33mWARNING\x1b[0m" in written
    assert "\x1b[31mERROR\x1b[0m" in written


def test_configuring_twice_attaches_one_handler() -> None:
    configure_logging()
    configure_logging()
    assert len(logger.handlers) == 1


def test_a_table_has_a_header_a_dashed_rule_and_aligned_columns() -> None:
    text = table(
        ("name", "count", "note"),
        [("alpha", "7", "first"), ("be", "120", "")],
        right=(1,),
    )
    assert text.split("\n") == [
        "name   count  note",
        "-----  -----  -----",
        "alpha      7  first",
        "be       120",
    ]


def test_a_plan_logs_one_line_at_info_and_its_tables_at_debug(
    caplog: pytest.LogCaptureFixture,
) -> None:
    mesh = Mesh(8, 2 * math.pi, 3)
    requests = {"energy": Capture("velocity", torch.zeros(3, 8, 8, 8))}
    with caplog.at_level(logging.INFO, logger="specflow"):
        Plan(requests, mesh, name="energy")
        evaluate(requests["energy"], mesh)
    assert caplog.messages == ["Plan energy: 1 nodes."]
    caplog.clear()
    with caplog.at_level(logging.DEBUG, logger="specflow"):
        Plan(requests, mesh, name="energy")
    assert caplog.messages[0] == "Plan energy: 1 nodes."
    assert len(caplog.messages) == 3
    assert caplog.messages[1].startswith("composite")
    assert caplog.messages[2].startswith("#")


def test_window_statistics_log_a_sentence_and_a_table_with_empty_missing_errors(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.INFO, logger="specflow"):
        log_window_statistics(
            10.0,
            20.0,
            [
                ("Injection rate", 0.10213, 0.0031),
                ("Dissipation", 0.10187, 0.0029),
                ("Re_lambda", 142.3, None),
            ],
        )
    assert caplog.messages == [
        "Statistics of the window from t = 10 to t = 20:\n"
        "quantity           mean  standard error\n"
        "--------------  -------  --------------\n"
        "Injection rate  0.10213          0.0031\n"
        "Dissipation     0.10187          0.0029\n"
        "Re_lambda         142.3"
    ]
