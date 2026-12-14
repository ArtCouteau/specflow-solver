"""The plans that evaluate expressions: nodes ordered, merged and run in one pass."""

import logging
import time
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, fields
from itertools import chain
from typing import cast

import torch

from specflow.graph.expressions import (
    Argument,
    Capture,
    Component,
    Composite,
    Constant,
    Expression,
    Geometry,
    Leaf,
    Multiply,
    Operation,
    Scale,
    Stack,
    Total,
)
from specflow.mesh import Mesh

PLAIN_TYPES = (bool, int, float, complex, str, tuple, type(None))

logger = logging.getLogger(__name__)

type _Node = Leaf | Operation
type _Visited = dict[int, tuple[Expression, int]]
type _Arguments = tuple[tuple[str, int | tuple[int, ...]], ...]
type _Step = tuple[str, int, int, int]

COMPUTE = "compute"
OPEN = "open"
TAKE_OVER = "take over"
ADD = "add"
FREE = "free"


@dataclass(slots=True)
class _Accumulator:
    """The running sum of a `Total`, and whether the plan may write it in place."""

    tensor: torch.Tensor
    owned: bool
    may_take_over: bool = False


class Plan:
    """The ordered, merged nodes of named requests, evaluated in one pass.

    When built, a plan reads its geometry from the mesh, makes its constants
    tensors, flattens a `Total` read only by another into it, and makes a static,
    deterministic schedule of steps: compute a node, open a `Total`, add a term into
    a `Total`, free a node. It computes no operation then, and every evaluation runs
    the schedule, which computes each operation once. A request of a geometry or a
    constant returns a copy, so the caller never holds the mesh's own arrays.

    A `Total` is the only node computed in place. It opens when its first term
    exists, taking over the term's buffer when every other reader of the term runs
    before its next add, and adds each term as soon as it exists, once with its
    count, fusing a product or a scaled term read only by `Total`s, which then never
    exists. It never writes a leaf, a requested tensor or a buffer another live
    tensor shares, and adds out of place when a term would change its shape or
    dtype.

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
        self._arguments: list[_Arguments] = []
        self._counts: dict[int, dict[int, int]] = {}
        self._built_by: list[str] = []
        self._indices: dict[object, int] = {}
        self._leaves: dict[int, torch.Tensor] = {}
        visited: _Visited = {}
        self._outputs = {
            request: self._visit(expression, "", visited)
            for request, expression in requests.items()
        }
        self._flatten()
        self._operands = [Plan._flat(arguments) for arguments in self._arguments]
        self._readers = self._find_readers()
        self._fused = self._find_fused()
        self._takeovers = self._find_takeovers()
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
        accumulators: dict[int, _Accumulator] = {}
        for kind, index, total, count in self._schedule:
            if kind == COMPUTE:
                self._compute(index, values, computed, accumulators)
            elif kind == FREE:
                del computed[index]
            elif kind == ADD:
                self._add(accumulators[total], index, count, computed, accumulators)
            else:
                accumulators[total] = self._open(
                    index, count, takes_over=kind == TAKE_OVER, computed=computed
                )
        return {
            request: computed[index].clone()
            if index in self._leaves
            else computed[index]
            for request, index in self._outputs.items()
        }

    def _compute(
        self,
        index: int,
        values: Mapping[str, torch.Tensor],
        computed: dict[int, torch.Tensor],
        accumulators: dict[int, _Accumulator],
    ) -> None:
        node = self._nodes[index]
        if isinstance(node, Argument):
            computed[index] = values[node.name]
        elif isinstance(node, Capture):
            computed[index] = node.tensor
        elif isinstance(node, Total):
            computed[index] = accumulators.pop(index).tensor
        elif isinstance(node, Operation):
            computed[index] = node.compute(
                self._mesh, **self._operand_tensors(index, computed)
            )

    def _operand_tensors(
        self, index: int, computed: Mapping[int, torch.Tensor]
    ) -> dict[str, torch.Tensor | tuple[torch.Tensor, ...]]:
        return {
            name: computed[operand]
            if isinstance(operand, int)
            else tuple(computed[i] for i in operand)
            for name, operand in self._arguments[index]
        }

    def _open(
        self,
        term: int,
        count: int,
        *,
        takes_over: bool,
        computed: Mapping[int, torch.Tensor],
    ) -> _Accumulator:
        node = self._nodes[term]
        if term in self._fused and isinstance(node, Operation):
            tensor = node.compute(self._mesh, **self._operand_tensors(term, computed))
            return _Accumulator(tensor.mul_(count) if count != 1 else tensor, True)
        if count != 1:
            return _Accumulator(computed[term] * count, owned=True)
        return _Accumulator(computed[term], owned=False, may_take_over=takes_over)

    def _add(
        self,
        accumulator: _Accumulator,
        term: int,
        count: int,
        computed: Mapping[int, torch.Tensor],
        accumulators: Mapping[int, _Accumulator],
    ) -> None:
        node = self._nodes[term]
        alpha: complex = count
        if term in self._fused and isinstance(node, Multiply):
            a, b = (computed[i] for i in self._operands[term])
            if Plan._fits(accumulator, alpha, (a, b), fused=True) and Plan._writable(
                accumulator, computed, accumulators
            ):
                accumulator.tensor.addcmul_(a, b, value=count)
                return
            value = a * b
        elif term in self._fused and isinstance(node, Scale):
            value = computed[self._operands[term][0]]
            alpha = node.factor * count
        else:
            value = computed[term]
        if Plan._fits(accumulator, alpha, (value,), fused=False) and Plan._writable(
            accumulator, computed, accumulators
        ):
            accumulator.tensor.add_(value, alpha=alpha)
            return
        addend = value if alpha == 1 else value * alpha
        accumulator.tensor = accumulator.tensor + addend
        accumulator.owned = True

    @staticmethod
    def _fits(
        accumulator: _Accumulator,
        alpha: complex,
        values: tuple[torch.Tensor, ...],
        *,
        fused: bool,
    ) -> bool:
        tensor = accumulator.tensor
        if not (tensor.is_floating_point() or tensor.is_complex()):
            return False
        if isinstance(alpha, complex) and not tensor.is_complex():
            return False
        if any(
            value.device != tensor.device and (fused or value.dim() > 0)
            for value in values
        ):
            return False
        if any(torch.result_type(tensor, value) != tensor.dtype for value in values):
            return False
        return all(
            value.dim() <= tensor.dim()
            and all(
                size in (1, own)
                for size, own in zip(reversed(value.shape), reversed(tensor.shape))
            )
            for value in values
        )

    @staticmethod
    def _writable(
        accumulator: _Accumulator,
        computed: Mapping[int, torch.Tensor],
        accumulators: Mapping[int, _Accumulator],
    ) -> bool:
        if accumulator.owned:
            return True
        if not accumulator.may_take_over:
            return False
        storage = accumulator.tensor.untyped_storage().data_ptr()
        others = (a.tensor for a in accumulators.values() if a is not accumulator)
        if any(
            tensor.untyped_storage().data_ptr() == storage
            for tensor in chain(computed.values(), others)
        ):
            return False
        accumulator.owned = True
        return True

    def description(self, *, full: bool = False) -> str:
        """Return the summary of the plan, or its table of nodes if `full`.

        The summary has one row per composite class that built nodes, with its
        number of nodes and the requests it serves, in order of first appearance.
        The table lists each node with what built it, its outputs, the `Total`s it
        opens, takes over or is added into, and its frees.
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
        rows = [("#", "node", "built by", "output", "accumulates", "frees")]
        accumulates: list[list[str]] = [[] for _ in self._nodes]
        for kind, index, total, count in self._schedule:
            if kind in (OPEN, TAKE_OVER, ADD):
                times = f" x{count}" if count != 1 else ""
                fused = " fused" if index in self._fused else ""
                accumulates[index].append(f"{kind} #{total}{times}{fused}")
        for index in range(len(self._nodes)):
            outputs = [r for r, output in self._outputs.items() if output == index]
            rows.append(
                (
                    str(index),
                    self._label(index),
                    self._built_by[index],
                    ", ".join(outputs),
                    ", ".join(accumulates[index]),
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
                pending.extend(self._operands[index])
        return found

    def _make_schedule(self) -> list[_Step]:
        schedule: list[_Step] = []
        for index in range(len(self._nodes)):
            if index not in self._fused:
                schedule.append((COMPUTE, index, -1, 0))
            for total in self._readers[index]:
                counts = self._counts.get(total)
                if counts is None:
                    continue
                kind = ADD
                if next(iter(counts)) == index:
                    kind = TAKE_OVER if self._takeovers.get(total) == index else OPEN
                schedule.append((kind, index, total, counts[index]))
            schedule.extend((FREE, freed, -1, 0) for freed in self._frees[index])
        return schedule

    def _flatten(self) -> None:
        readers = Counter(
            operand
            for arguments in self._arguments
            for operand in set(Plan._flat(arguments))
        )
        requested = set(self._outputs.values())
        absorbed: set[int] = set()
        flattened: dict[int, dict[int, int]] = {}
        for index, counts in self._counts.items():
            merged: Counter[int] = Counter()
            for term, count in counts.items():
                if term in flattened and readers[term] == 1 and term not in requested:
                    absorbed.add(term)
                    for inner, inner_count in flattened[term].items():
                        merged[inner] += count * inner_count
                else:
                    merged[term] += count
            flattened[index] = dict(sorted(merged.items()))
        kept = [index for index in range(len(self._nodes)) if index not in absorbed]
        renumbered = {old: new for new, old in enumerate(kept)}
        self._nodes = [self._nodes[old] for old in kept]
        self._built_by = [self._built_by[old] for old in kept]
        self._counts = {
            renumbered[total]: {renumbered[t]: c for t, c in counts.items()}
            for total, counts in flattened.items()
            if total not in absorbed
        }
        self._arguments = [
            (("terms", tuple(self._counts[new])),)
            if new in self._counts
            else Plan._renumbered(self._arguments[old], renumbered)
            for new, old in enumerate(kept)
        ]
        self._leaves = {renumbered[i]: t for i, t in self._leaves.items()}
        self._outputs = {r: renumbered[i] for r, i in self._outputs.items()}

    @staticmethod
    def _renumbered(arguments: _Arguments, renumbered: Mapping[int, int]) -> _Arguments:
        return tuple(
            (
                name,
                renumbered[operand]
                if isinstance(operand, int)
                else tuple(renumbered[i] for i in operand),
            )
            for name, operand in arguments
        )

    def _find_readers(self) -> list[list[int]]:
        readers: list[list[int]] = [[] for _ in self._nodes]
        for reader, operands in enumerate(self._operands):
            for operand in dict.fromkeys(operands):
                readers[operand].append(reader)
        return readers

    def _find_fused(self) -> frozenset[int]:
        requested = set(self._outputs.values())
        return frozenset(
            index
            for index, node in enumerate(self._nodes)
            if isinstance(node, Multiply | Scale)
            and index not in requested
            and self._readers[index]
            and all(reader in self._counts for reader in self._readers[index])
        )

    def _find_takeovers(self) -> dict[int, int]:
        requested = set(self._outputs.values())
        takeovers: dict[int, int] = {}
        for total, counts in self._counts.items():
            terms = list(counts)
            first = terms[0]
            if (
                len(terms) > 1
                and counts[first] == 1
                and first not in self._fused
                and first not in requested
                and first not in takeovers.values()
                and isinstance(self._nodes[first], Operation)
                and all(
                    self._held_until(first, reader) < terms[1]
                    for reader in self._readers[first]
                    if reader != total
                )
            ):
                takeovers[total] = first
        return takeovers

    def _held_until(self, term: int, reader: int) -> int:
        counts = self._counts.get(reader)
        if counts is None:
            return reader
        terms = list(counts)
        if terms[0] == term and counts[term] == 1 and len(terms) > 1:
            return terms[1]
        return term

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
        if isinstance(expression, Component) and isinstance(expression.field, Stack):
            stacked = expression.field.components
            index = self._visit(stacked[expression.index[0]], built_by, visited)
        elif isinstance(expression, Composite):
            expanded = expression.expand(self._mesh)
            index = self._visit(expanded, type(expression).__name__, visited)
        elif isinstance(expression, Operation | Leaf):
            arguments = tuple(
                (
                    field,
                    self._visit(operand, built_by, visited)
                    if isinstance(operand, Expression)
                    else tuple(self._visit(o, built_by, visited) for o in operand),
                )
                for field, operand in Plan._operand_fields(expression)
            )
            index = self._intern(expression, arguments, built_by)
        else:
            raise TypeError(
                f"{expression!r} is neither a leaf, an operation nor a composite"
            )
        visited[id(expression)] = (expression, index)
        return index

    def _intern(self, node: _Node, arguments: _Arguments, built_by: str) -> int:
        counts: dict[int, int] = {}
        if isinstance(node, Multiply):
            a, b = sorted(Plan._flat(arguments))
            arguments = (("a", a), ("b", b))
        elif isinstance(node, Total):
            counts = dict(sorted(Counter(Plan._flat(arguments)).items()))
            arguments = (("terms", tuple(counts)),)
        key: object = node
        if not isinstance(node, Capture):
            key = (type(node), arguments, tuple(counts.items()), Plan._parameters(node))
        index = self._indices.get(key)
        if index is None:
            index = len(self._nodes)
            self._indices[key] = index
            self._nodes.append(node)
            self._arguments.append(arguments)
            if isinstance(node, Total):
                self._counts[index] = counts
            self._built_by.append(built_by)
            self._read(index)
        return index

    @staticmethod
    def _flat(arguments: _Arguments) -> tuple[int, ...]:
        return tuple(
            index
            for _, operand in arguments
            for index in ((operand,) if isinstance(operand, int) else operand)
        )

    def _read(self, index: int) -> None:
        node = self._nodes[index]
        if isinstance(node, Geometry):
            self._leaves[index] = node.read(self._mesh)
        elif isinstance(node, Constant):
            self._leaves[index] = torch.tensor(
                node.value, dtype=self._mesh.dtype, device=self._mesh.device
            )

    def _last_reads(self) -> list[list[int]]:
        requested = set(self._outputs.values())
        frees: list[list[int]] = [[] for _ in self._nodes]
        for index, node in enumerate(self._nodes):
            if (
                isinstance(node, Operation)
                and index not in requested
                and index not in self._fused
            ):
                readers = (r for r in self._readers[index] if r not in self._counts)
                frees[max(readers, default=index)].append(index)
        return frees

    def _label(self, index: int) -> str:
        node = self._nodes[index]
        counts = self._counts.get(index, {})
        parts = [
            f"#{operand}"
            + (f" x{counts[operand]}" if counts.get(operand, 1) != 1 else "")
            for operand in self._operands[index]
        ]
        parts += [
            f"{name}={Plan._format(value)}" for name, value in Plan._parameters(node)
        ]
        return f"{type(node).__name__}({', '.join(parts)})"

    @staticmethod
    def _operand_fields(
        expression: Expression,
    ) -> list[tuple[str, Expression | tuple[Expression, ...]]]:
        operands: list[tuple[str, Expression | tuple[Expression, ...]]] = []
        for field in fields(expression):
            value: object = getattr(expression, field.name)
            if isinstance(value, Expression):
                operands.append((field.name, value))
            elif expressions := Plan._operand_tuple(value):
                operands.append((field.name, expressions))
        return operands

    @staticmethod
    def _parameters(expression: Expression) -> tuple[tuple[str, object], ...]:
        values = (
            (field.name, getattr(expression, field.name))
            for field in fields(expression)
        )
        return tuple(
            (name, value)
            for name, value in values
            if not isinstance(value, Expression) and not Plan._operand_tuple(value)
        )

    @staticmethod
    def _operand_tuple(value: object) -> tuple[Expression, ...]:
        if not isinstance(value, tuple):
            return ()
        items = cast("tuple[object, ...]", value)
        expressions = tuple(item for item in items if isinstance(item, Expression))
        return expressions if len(expressions) == len(items) else ()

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
