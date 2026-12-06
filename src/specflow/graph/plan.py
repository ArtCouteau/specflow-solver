"""The plans that evaluate expressions: their nodes ordered, merged and run in one pass.

A plan expands each composite, merges equal nodes and orders them depth first. Its
table names, for each node, the composites that built it.
"""

import logging
from collections.abc import Mapping
from dataclasses import dataclass, fields

import torch

from specflow.graph.expressions import Composite, Expression, Input, Operation
from specflow.mesh import Mesh

PLAIN_TYPES = (bool, int, float, str, tuple, type(None))

logger = logging.getLogger(__name__)


type _Node = Input | Operation


class Plan:
    """The ordered, merged nodes of named requests, evaluated in one pass.

    The plan expands every composite with the mesh, leaving out any operand its
    expansion does not read, merges equal nodes and orders the nodes depth first in
    request order, each just before its first reader. A pass frees each operation
    after its last reader unless it is requested. The plan logs ``description()``
    once, when built, at ``log_level``.

    Raises:
        TypeError: A request holds an expression that is neither an input, an
            operation nor a composite.
    """

    def __init__(
        self,
        requests: Mapping[str, Expression],
        mesh: Mesh,
        *,
        name: str,
        log_level: int = logging.INFO,
    ) -> None:
        self.name = name
        self._mesh = mesh
        self._nodes: list[_Node] = []
        self._operands: list[tuple[tuple[str, int], ...]] = []
        self._built_by: list[list[str]] = []
        self._indices: dict[tuple[object, ...], int] = {}
        scope = _Scope({}, {})
        self._outputs = {
            request: self._visit(expression, None, scope)
            for request, expression in requests.items()
        }
        self._frees = self._last_reads()
        self.input_names = frozenset(
            node.name for node in self._nodes if isinstance(node, Input)
        )
        logger.log(log_level, self.description())

    def evaluate(self, /, **inputs: torch.Tensor) -> dict[str, torch.Tensor]:
        """Return the tensor of each request, computed from the inputs bound by name.

        Inputs the plan does not read are ignored.

        Raises:
            ValueError: An input the plan reads is missing.
        """
        missing = sorted(self.input_names - inputs.keys())
        if missing:
            raise ValueError(f"plan {self.name} misses the inputs {', '.join(missing)}")
        values: dict[int, torch.Tensor] = {}
        for index, node in enumerate(self._nodes):
            if isinstance(node, Input):
                values[index] = inputs[node.name]
            else:
                operands = {name: values[i] for name, i in self._operands[index]}
                values[index] = node.compute(self._mesh, **operands)
            for freed in self._frees[index]:
                del values[freed]
        return {request: values[index] for request, index in self._outputs.items()}

    def description(self) -> str:
        """Return the table of the nodes, with what built them, outputs and frees."""
        rows = [("#", "node", "built by", "output", "frees")]
        for index in range(len(self._nodes)):
            outputs = [r for r, output in self._outputs.items() if output == index]
            rows.append(
                (
                    str(index),
                    self._label(index),
                    ", ".join(self._built_by[index]),
                    ", ".join(outputs),
                    ", ".join(map(str, self._frees[index])),
                )
            )
        widths = [max(len(row[column]) for row in rows) for column in range(5)]
        lines = [f"plan {self.name}: {len(self._nodes)} nodes"]
        for row in rows:
            cells = (cell.ljust(width) for cell, width in zip(row, widths))
            lines.append(" | ".join(cells).rstrip())
        return "\n".join(lines)

    def _visit(self, expression: Expression, label: str | None, scope: "_Scope") -> int:
        deferred = scope.operands.get(id(expression))
        if deferred is not None:
            return self._visit(*deferred)
        visited = scope.visited.get(id(expression))
        if visited is not None:
            return visited[1]
        if isinstance(expression, Composite):
            inner = _Scope(
                {
                    id(operand): (operand, label, scope)
                    for _, operand in _operand_fields(expression)
                },
                {},
            )
            expanded = expression.expand(self._mesh)
            index = self._visit(expanded, type(expression).__name__, inner)
        elif isinstance(expression, Operation | Input):
            operands = tuple(
                (field, self._visit(operand, label, scope))
                for field, operand in _operand_fields(expression)
            )
            index = self._intern(expression, operands, label)
        else:
            raise TypeError(
                f"{expression!r} is neither an input, an operation nor a composite"
            )
        scope.visited[id(expression)] = (expression, index)
        return index

    def _intern(
        self, node: _Node, operands: tuple[tuple[str, int], ...], label: str | None
    ) -> int:
        key = (type(node), operands, _parameters(node))
        index = self._indices.get(key)
        if index is None:
            index = len(self._nodes)
            self._indices[key] = index
            self._nodes.append(node)
            self._operands.append(operands)
            self._built_by.append([])
        built_by = self._built_by[index]
        if label is not None and label not in built_by:
            built_by.append(label)
        return index

    def _last_reads(self) -> list[list[int]]:
        last_readers = {
            operand: reader
            for reader, operands in enumerate(self._operands)
            for _, operand in operands
        }
        requested = set(self._outputs.values())
        frees: list[list[int]] = [[] for _ in self._nodes]
        for index, node in enumerate(self._nodes):
            if isinstance(node, Operation) and index not in requested:
                frees[last_readers[index]].append(index)
        return frees

    def _label(self, index: int) -> str:
        node = self._nodes[index]
        parts = [f"#{operand}" for _, operand in self._operands[index]]
        parts += [f"{name}={_format(value)}" for name, value in _parameters(node)]
        return f"{type(node).__name__}({', '.join(parts)})"


def evaluate(
    expression: Expression, mesh: Mesh, /, **inputs: torch.Tensor
) -> torch.Tensor:
    """Return the tensor of one expression, computed from the inputs bound by name.

    The plan is logged at debug level, so that a loop over snapshots logs it quietly.

    Raises:
        ValueError: An input the expression reads is missing.
    """
    plan = Plan(
        {"expression": expression}, mesh, name="evaluate", log_level=logging.DEBUG
    )
    return plan.evaluate(**inputs)["expression"]


@dataclass(frozen=True)
class _Scope:
    operands: dict[int, tuple[Expression, str | None, "_Scope"]]
    visited: dict[int, tuple[Expression, int]]


def _operand_fields(expression: Expression) -> list[tuple[str, Expression]]:
    values = (
        (field.name, getattr(expression, field.name)) for field in fields(expression)
    )
    return [(name, value) for name, value in values if isinstance(value, Expression)]


def _parameters(expression: Expression) -> tuple[tuple[str, object], ...]:
    values = (
        (field.name, getattr(expression, field.name)) for field in fields(expression)
    )
    return tuple(
        (name, value) for name, value in values if not isinstance(value, Expression)
    )


def _format(value: object) -> str:
    if type(value) in PLAIN_TYPES:
        return repr(value)
    if isinstance(value, type):
        return value.__name__
    return type(value).__name__
