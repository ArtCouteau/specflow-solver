"""The plans that evaluate expressions: nodes ordered, merged and run in one pass."""

import logging
import time
from collections.abc import Callable, Mapping
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass, fields
from typing import cast

import torch
import torch._functorch.config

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
type _Runner = Callable[[list[torch.Tensor]], list[torch.Tensor]]


@dataclass(frozen=True)
class PlanOptions:
    """How a plan is evaluated: timed or not, compiled or not.

    ``compile`` has Inductor compile the plan's evaluation, and ``compile_complex``
    also has it split complex tensors into real pairs, so that it fuses spectral
    pointwise operations too; it needs ``compile``.
    """

    timed: bool = False
    compile: bool = False
    compile_complex: bool = False

    def __post_init__(self) -> None:
        if self.compile_complex and not self.compile:
            raise ValueError("compile_complex needs compile")


class Plan:
    """The ordered, merged nodes of named requests, evaluated in one pass.

    When built, a plan reads its geometry from the mesh and makes its constants
    tensors; it computes no operation then, and every evaluation computes each
    operation once. A request of a geometry or a constant returns a copy, so the
    caller never holds the mesh's own arrays.

    A timed plan synchronizes the mesh's device (CUDA or MPS) before and after each
    evaluation, and keeps its number of evaluations and their total wall time.

    A compiled plan has ``torch.compile`` compile its whole evaluation at the
    first, which logs its wall time, compilation included. Every leaf, geometry and
    constants too, is an input of the compiled function, so the compiler copies no
    mesh array and computes no node in advance.
    """

    def __init__(
        self,
        requests: Mapping[str, Expression],
        mesh: Mesh,
        *,
        name: str,
        log_level: int = logging.INFO,
        options: PlanOptions = PlanOptions(),
    ) -> None:
        self.name = name
        self.evaluations = 0
        self.total_time = 0.0
        self._options = options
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
        self.arguments = frozenset(
            node.name for node in self._nodes if isinstance(node, Argument)
        )
        self.captures = frozenset(
            node for node in self._nodes if isinstance(node, Capture)
        )
        self._inputs = [
            index for index, node in enumerate(self._nodes) if isinstance(node, Leaf)
        ]
        self._requested = list(dict.fromkeys(self._outputs.values()))
        self._runner = self._generate()
        self._compiled_once = False
        if options.compile:
            self._runner = torch.compile(self._runner, dynamic=False)
        logger.log(log_level, self.description())

    def evaluate(self, values: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Return the tensor of each request from the arguments' values, by name.

        A missing argument is refused, and the values the plan does not read are
        ignored. Each capture is read as it is now.
        """
        if not self._options.timed:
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
        inputs = [self._input(index, values) for index in self._inputs]
        outputs = dict(zip(self._requested, self._call(inputs), strict=True))
        return {
            request: outputs[index].clone() if index in self._leaves else outputs[index]
            for request, index in self._outputs.items()
        }

    def _input(self, index: int, values: Mapping[str, torch.Tensor]) -> torch.Tensor:
        node = self._nodes[index]
        if isinstance(node, Argument):
            return values[node.name]
        if isinstance(node, Capture):
            return node.tensor
        return self._leaves[index]

    def _call(self, inputs: list[torch.Tensor]) -> list[torch.Tensor]:
        first = self._options.compile and not self._compiled_once
        start = time.perf_counter()
        with self._complex_wrapper():
            outputs = self._runner(inputs)
        if first:
            self._synchronize()
            self._compiled_once = True
            logger.info(
                f"plan {self.name} compiled and evaluated once in "
                f"{time.perf_counter() - start:.3f} s"
            )
        return outputs

    def _complex_wrapper(self) -> AbstractContextManager[object]:
        if not self._options.compile_complex:
            return nullcontext()
        return torch._functorch.config.patch(enable_complex_wrapper=True)

    def _generate(self) -> _Runner:
        """Return the plan's evaluation as straight-line code of its own.

        Each operation is one line, each free a ``del``, so a compiler sees no loop
        to unroll, resumes after a graph break at a line no other node shares, and
        keeps the plan's compiled graphs apart from other plans'.
        """
        lines = ["def run(inputs):"]
        if self._inputs:
            lines.append(f"    {''.join(f'v{i}, ' for i in self._inputs)}= inputs")
        for index, node in enumerate(self._nodes):
            if isinstance(node, Operation):
                operands = "".join(
                    f", {name}=v{i}" for name, i in self._operands[index]
                )
                lines.append(f"    v{index} = nodes[{index}].compute(mesh{operands})")
            if self._frees[index]:
                lines.append(
                    f"    del {', '.join(f'v{i}' for i in self._frees[index])}"
                )
        lines.append(f"    return [{', '.join(f'v{i}' for i in self._requested)}]")
        namespace: dict[str, object] = {"nodes": self._nodes, "mesh": self._mesh}
        exec(compile("\n".join(lines), f"<plan {self.name}>", "exec"), namespace)
        return cast(_Runner, namespace["run"])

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
