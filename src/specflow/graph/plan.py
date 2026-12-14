"""The plans that evaluate expressions: nodes ordered, merged and run in one pass."""

import logging
import time
from collections.abc import Mapping
from dataclasses import fields

import torch

from specflow.graph.expressions import (
    Argument,
    Capture,
    Composite,
    Constant,
    Expression,
    Geometry,
    Leaf,
    Operation,
)
from specflow.mesh import Mesh

PLAIN_TYPES = (bool, int, float, complex, str, tuple, type(None))

logger = logging.getLogger(__name__)

type _Node = Leaf | Operation
type _Visited = dict[int, tuple[Expression, int]]
type _Step = tuple[str, int]

COMPUTE = "compute"
FREE = "free"


class Plan:
    """The ordered, merged nodes of named requests, evaluated in one pass.

    When built, a plan reads its geometry from the mesh, makes its constants
    tensors and makes a static, deterministic schedule of steps (compute a node,
    free a node); it computes no operation then, and every evaluation runs the
    schedule, which computes each operation once. A request of a geometry or a
    constant returns a copy, so the caller never holds the mesh's own arrays.

    A timed plan synchronizes the mesh's device (CUDA or MPS) before and after each
    evaluation, and keeps its number of evaluations and their total wall time.
    """

    def __init__(
        self,
        requests: Mapping[str, Expression],
        mesh: Mesh,
        *,
        name: str,
        log_level: int = logging.INFO,
        timed: bool = False,
    ) -> None:
        self.name = name
        self.evaluations = 0
        self.total_time = 0.0
        self._timed = timed
        self._mesh = mesh
        self._nodes: list[_Node] = []
        self._operands: list[tuple[tuple[str, int], ...]] = []
        self._built_by: list[str] = []
        self._indices: dict[object, int] = {}
        self._leaves: dict[int, torch.Tensor] = {}
        visited: _Visited = {}
        self._outputs = {
            request: self._visit(expression, "", visited)
            for request, expression in requests.items()
        }
        self._frees = self._last_reads()
        self._schedule = self._make_schedule()
        self.arguments = frozenset(
            node.name for node in self._nodes if isinstance(node, Argument)
        )
        self.captures = frozenset(
            node for node in self._nodes if isinstance(node, Capture)
        )
        logger.log(log_level, self.description())
        logger.debug(self.description(full=True))

    def evaluate(self, values: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Return the tensor of each request from the arguments' values, by name.

        A missing argument is refused, and the values the plan does not read are
        ignored. Each capture is read as it is now.
        """
        if not self._timed:
            return self._evaluate(values)
        self._synchronize()
        start = time.perf_counter()
        results = self._evaluate(values)
        self._synchronize()
        self.total_time += time.perf_counter() - start
        self.evaluations += 1
        return results

    def _evaluate(self, values: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        missing = sorted(self.arguments - values.keys())
        if missing:
            raise ValueError(
                f"plan {self.name} misses the arguments {', '.join(missing)}"
            )
        computed = dict(self._leaves)
        for kind, index in self._schedule:
            node = self._nodes[index]
            if kind == FREE:
                del computed[index]
            elif isinstance(node, Argument):
                computed[index] = values[node.name]
            elif isinstance(node, Capture):
                computed[index] = node.tensor
            elif isinstance(node, Operation):
                operands = {name: computed[i] for name, i in self._operands[index]}
                computed[index] = node.compute(self._mesh, **operands)
        return {
            request: computed[index].clone()
            if index in self._leaves
            else computed[index]
            for request, index in self._outputs.items()
        }

    def description(self, *, full: bool = False) -> str:
        """Return the summary of the plan, or its table of nodes if `full`.

        The summary has one row per composite class that built nodes, with its
        number of nodes and the requests it serves, in order of first appearance.
        The table lists each node with what built it, its outputs and its frees.
        """
        if full:
            return self._table()
        return self._summary()

    def _summary(self) -> str:
        counts: dict[str, int] = {}
        for built_by in self._built_by:
            if built_by:
                counts[built_by] = counts.get(built_by, 0) + 1
        served: dict[str, list[str]] = {composite: [] for composite in counts}
        for request, output in self._outputs.items():
            for composite in {self._built_by[i] for i in self._reachable(output)}:
                if composite:
                    served[composite].append(request)
        rows = [("composite", "nodes", "requests")]
        rows += [
            (composite, str(count), ", ".join(served[composite]))
            for composite, count in counts.items()
        ]
        return self._render(rows, f"plan {self.name}: {len(self._nodes)} nodes")

    def _table(self) -> str:
        rows = [("#", "node", "built by", "output", "frees")]
        for index in range(len(self._nodes)):
            outputs = [r for r, output in self._outputs.items() if output == index]
            rows.append(
                (
                    str(index),
                    self._label(index),
                    self._built_by[index],
                    ", ".join(outputs),
                    ", ".join(map(str, self._frees[index])),
                )
            )
        return self._render(rows, f"plan {self.name}: {len(self._nodes)} nodes")

    @staticmethod
    def _render(rows: list[tuple[str, ...]], title: str) -> str:
        widths = [
            max(len(row[column]) for row in rows) for column in range(len(rows[0]))
        ]
        lines = [title]
        for row in rows:
            cells = (cell.ljust(width) for cell, width in zip(row, widths))
            lines.append(" | ".join(cells).rstrip())
        return "\n".join(lines)

    def _reachable(self, output: int) -> set[int]:
        found: set[int] = set()
        pending = [output]
        while pending:
            index = pending.pop()
            if index not in found:
                found.add(index)
                pending.extend(operand for _, operand in self._operands[index])
        return found

    def _make_schedule(self) -> list[_Step]:
        schedule: list[_Step] = []
        for index in range(len(self._nodes)):
            schedule.append((COMPUTE, index))
            schedule.extend((FREE, freed) for freed in self._frees[index])
        return schedule

    def _synchronize(self) -> None:
        device = self._mesh.device
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elif device.type == "mps":
            torch.mps.synchronize()

    def _visit(self, expression: Expression, built_by: str, visited: _Visited) -> int:
        seen = visited.get(id(expression))
        if seen is not None:
            return seen[1]
        if isinstance(expression, Composite):
            expanded = expression.expand(self._mesh)
            index = self._visit(expanded, type(expression).__name__, visited)
        elif isinstance(expression, Operation | Leaf):
            operands = tuple(
                (field, self._visit(operand, built_by, visited))
                for field, operand in Plan._operand_fields(expression)
            )
            index = self._intern(expression, operands, built_by)
        else:
            raise TypeError(
                f"{expression!r} is neither a leaf, an operation nor a composite"
            )
        visited[id(expression)] = (expression, index)
        return index

    def _intern(
        self, node: _Node, operands: tuple[tuple[str, int], ...], built_by: str
    ) -> int:
        key: object = node
        if not isinstance(node, Capture):
            key = (type(node), operands, Plan._parameters(node))
        index = self._indices.get(key)
        if index is None:
            index = len(self._nodes)
            self._indices[key] = index
            self._nodes.append(node)
            self._operands.append(operands)
            self._built_by.append(built_by)
            self._read(index)
        return index

    def _read(self, index: int) -> None:
        node = self._nodes[index]
        if isinstance(node, Geometry):
            self._leaves[index] = node.read(self._mesh)
        elif isinstance(node, Constant):
            self._leaves[index] = torch.tensor(
                node.value, dtype=self._mesh.dtype, device=self._mesh.device
            )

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
        parts += [
            f"{name}={Plan._format(value)}" for name, value in Plan._parameters(node)
        ]
        return f"{type(node).__name__}({', '.join(parts)})"

    @staticmethod
    def _operand_fields(expression: Expression) -> list[tuple[str, Expression]]:
        values = (
            (field.name, getattr(expression, field.name))
            for field in fields(expression)
        )
        return [
            (name, value) for name, value in values if isinstance(value, Expression)
        ]

    @staticmethod
    def _parameters(expression: Expression) -> tuple[tuple[str, object], ...]:
        values = (
            (field.name, getattr(expression, field.name))
            for field in fields(expression)
        )
        return tuple(
            (name, value) for name, value in values if not isinstance(value, Expression)
        )

    @staticmethod
    def _format(value: object) -> str:
        if type(value) in PLAIN_TYPES:
            return repr(value)
        if isinstance(value, type):
            return value.__name__
        return type(value).__name__


def evaluate(
    expression: Expression,
    mesh: Mesh,
    values: Mapping[str, torch.Tensor] | None = None,
) -> torch.Tensor:
    """Return the tensor of one expression from the arguments' values, by name."""
    plan = Plan(
        {"expression": expression}, mesh, name="evaluate", log_level=logging.DEBUG
    )
    return plan.evaluate({} if values is None else values)["expression"]
