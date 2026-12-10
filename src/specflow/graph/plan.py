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


class Plan:
    """The ordered, merged nodes of named requests, evaluated in one pass.

    When built, a plan computes every geometry and constant node, and every
    operation all of whose operands are so computed, and keeps those tensors.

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
        self._fixed: dict[int, torch.Tensor] = {}
        self._folded: frozenset[int] = frozenset()
        visited: _Visited = {}
        self._outputs = {
            request: self._visit(expression, "", visited)
            for request, expression in requests.items()
        }
        self._fold()
        self._frees = self._last_reads()
        self.arguments = frozenset(
            node.name for node in self._nodes if isinstance(node, Argument)
        )
        self.captures = frozenset(
            node for node in self._nodes if isinstance(node, Capture)
        )
        logger.log(log_level, self.description())

    def evaluate(self, values: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Return the tensor of each request from the arguments' values, by name.

        A missing argument is refused, and the values the plan does not read are
        ignored. Each capture is read as it is now. A request computed when the
        plan was built is returned as a copy.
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
        computed = dict(self._fixed)
        for index, node in enumerate(self._nodes):
            if index in self._folded:
                continue
            if isinstance(node, Argument):
                computed[index] = values[node.name]
            elif isinstance(node, Capture):
                computed[index] = node.tensor
            elif isinstance(node, Operation):
                operands = {name: computed[i] for name, i in self._operands[index]}
                computed[index] = node.compute(self._mesh, **operands)
            for freed in self._frees[index]:
                del computed[freed]
        return {
            request: computed[index].clone()
            if index in self._folded
            else computed[index]
            for request, index in self._outputs.items()
        }

    def description(self) -> str:
        """Return the table of the nodes, with what built them, outputs and frees."""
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
        widths = [max(len(row[column]) for row in rows) for column in range(5)]
        lines = [f"plan {self.name}: {len(self._nodes)} nodes"]
        for row in rows:
            cells = (cell.ljust(width) for cell, width in zip(row, widths))
            lines.append(" | ".join(cells).rstrip())
        return "\n".join(lines)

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
            self._fix(index)
        return index

    def _fix(self, index: int) -> None:
        node = self._nodes[index]
        if isinstance(node, Geometry):
            self._fixed[index] = node.read(self._mesh)
        elif isinstance(node, Constant):
            self._fixed[index] = torch.tensor(
                node.value, dtype=self._mesh.dtype, device=self._mesh.device
            )
        elif isinstance(node, Operation) and all(
            operand in self._fixed for _, operand in self._operands[index]
        ):
            operands = {name: self._fixed[i] for name, i in self._operands[index]}
            self._fixed[index] = node.compute(self._mesh, **operands)

    def _fold(self) -> None:
        self._folded = frozenset(self._fixed)
        read = set(self._outputs.values())
        for reader, operands in enumerate(self._operands):
            if reader not in self._fixed:
                read.update(operand for _, operand in operands)
        for index in self._fixed.keys() - read:
            del self._fixed[index]

    def _last_reads(self) -> list[list[int]]:
        last_readers = {
            operand: reader
            for reader, operands in enumerate(self._operands)
            for _, operand in operands
        }
        requested = set(self._outputs.values())
        frees: list[list[int]] = [[] for _ in self._nodes]
        for index, node in enumerate(self._nodes):
            folded = index in self._folded
            if isinstance(node, Operation) and index not in requested and not folded:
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
