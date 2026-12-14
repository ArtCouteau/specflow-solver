"""The plans that evaluate expressions: nodes ordered, merged and run in one pass."""

import logging
import time
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from itertools import chain

import torch

from specflow.graph.expressions import (
    Argument,
    Capture,
    Constant,
    Expression,
    Geometry,
    Multiply,
    Operation,
    Scale,
    Total,
)
from specflow.graph.lowering import (
    Arguments,
    Entry,
    Lowering,
    Node,
    Slot,
    flat,
    parameters,
)
from specflow.mesh import Mesh

PLAIN_TYPES = (bool, int, float, complex, str, tuple, type(None))

logger = logging.getLogger(__name__)

type _Step = tuple[str, int, int, int, Slot]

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
    axes_after: int
    may_take_over: bool = False


class Plan:
    """The ordered, merged nodes of named requests, evaluated in one pass.

    When built, a plan reads its geometry from the mesh, makes its constants
    tensors, flattens a `Total` read only by another into it, and makes a static,
    deterministic schedule of steps: compute a node, open a `Total`, add a term into
    a `Total`, free a node. It computes no operation then, and every evaluation runs
    the schedule, which computes each operation once. A request that shares storage
    with a leaf, other than an argument requested whole, returns a copy.

    A `Total` is the only node computed in place. It opens when its first term
    exists, taking over the term's buffer when every other reader of the term runs
    before its next add, and adds each term as soon as it exists, once with its
    count, fusing a product or a scaled term read only by `Total`s, which then never
    exists. A fused term that is the last read of an operand is added as soon as its
    operands exist; any other fused term waits until its `Total` opens on another
    term, or until just before the `Total` if no other term opens it. It never writes
    a leaf, a requested tensor or a buffer another live tensor shares, and adds out
    of place when a term would change its shape or dtype.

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
        lowering = Lowering(requests, mesh)
        table = lowering.table
        self._nodes: list[Node] = table.nodes
        self._arguments: list[Arguments] = table.arguments
        self._counts: dict[int, dict[Entry, int]] = table.counts
        self._axes_after: dict[int, int] = table.axes_after
        self._built_by: list[str] = table.built_by
        self._outputs = lowering.outputs
        self._leaves: dict[int, torch.Tensor] = {}
        for index in range(len(self._nodes)):
            self._read(index)
        self._flatten()
        self._operands = [flat(arguments) for arguments in self._arguments]
        self._readers = self._find_readers()
        self._fused = self._find_fused()
        self._deferred = self._find_deferred()
        self._times = self._find_times()
        self._orders = {total: self._ordered(total) for total in self._counts}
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
        for kind, index, total, count, slot in self._schedule:
            if kind == COMPUTE:
                self._compute(index, values, computed, accumulators)
            elif kind == FREE:
                del computed[index]
            elif kind == ADD:
                accumulator = accumulators[total]
                self._add(accumulator, index, count, slot, computed, accumulators)
            elif slot:
                accumulators[total] = self._open_slot(
                    index, count, slot, self._axes_after[total], computed
                )
            else:
                accumulators[total] = self._open(
                    index,
                    count,
                    self._axes_after[total],
                    takes_over=kind == TAKE_OVER,
                    computed=computed,
                )
        held = {
            tensor.untyped_storage().data_ptr()
            for tensor in chain(
                self._leaves.values(),
                (node.tensor for node in self.captures),
                (values[name] for name in self.arguments),
            )
        }
        return {
            request: computed[index].clone()
            if computed[index].untyped_storage().data_ptr() in held
            and not isinstance(self._nodes[index], Argument)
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
        axes_after: int,
        *,
        takes_over: bool,
        computed: Mapping[int, torch.Tensor],
    ) -> _Accumulator:
        node = self._nodes[term]
        if term in self._fused and isinstance(node, Operation):
            tensor = node.compute(self._mesh, **self._operand_tensors(term, computed))
            tensor = tensor.mul_(count) if count != 1 else tensor
            return _Accumulator(tensor, owned=True, axes_after=axes_after)
        if count != 1:
            return _Accumulator(computed[term] * count, True, axes_after)
        return _Accumulator(computed[term], False, axes_after, takes_over)

    def _open_slot(
        self,
        term: int,
        count: int,
        slot: Slot,
        axes_after: int,
        computed: Mapping[int, torch.Tensor],
    ) -> _Accumulator:
        node = self._nodes[term]
        if term in self._fused and isinstance(node, Operation):
            value = node.compute(self._mesh, **self._operand_tensors(term, computed))
        else:
            value = computed[term]
        shape = list(value.shape)
        for _ in slot:
            shape.insert(len(shape) - axes_after, self._mesh.dimension)
        accumulator = _Accumulator(value.new_zeros(shape), True, axes_after)
        Plan._view(accumulator, slot).add_(value, alpha=count)
        return accumulator

    def _add(
        self,
        accumulator: _Accumulator,
        term: int,
        count: int,
        slot: Slot,
        computed: Mapping[int, torch.Tensor],
        accumulators: Mapping[int, _Accumulator],
    ) -> None:
        node = self._nodes[term]
        alpha: complex = count
        if term in self._fused and isinstance(node, Multiply):
            a, b = (computed[i] for i in self._operands[term])
            if self._fits(accumulator, slot, alpha, (a, b), fused=True) and (
                Plan._writable(accumulator, computed, accumulators)
            ):
                Plan._view(accumulator, slot).addcmul_(a, b, value=count)
                return
            value = a * b
        elif term in self._fused and isinstance(node, Scale):
            value = computed[self._operands[term][0]]
            alpha = node.factor * count
        else:
            value = computed[term]
        if self._fits(accumulator, slot, alpha, (value,), fused=False) and (
            Plan._writable(accumulator, computed, accumulators)
        ):
            Plan._view(accumulator, slot).add_(value, alpha=alpha)
            return
        addend = value if alpha == 1 else value * alpha
        if slot:
            tensor = accumulator.tensor
            dtype = torch.result_type(tensor, addend)
            accumulator.tensor = tensor.to(dtype=dtype, copy=True)
            accumulator.owned = True
            Plan._view(accumulator, slot).add_(addend)
            return
        accumulator.tensor = accumulator.tensor + addend
        accumulator.owned = True

    @staticmethod
    def _view(accumulator: _Accumulator, slot: Slot) -> torch.Tensor:
        tensor = accumulator.tensor
        for position in reversed(slot):
            tensor = tensor.select(-accumulator.axes_after - 1, position)
        return tensor

    def _fits(
        self,
        accumulator: _Accumulator,
        slot: Slot,
        alpha: complex,
        values: tuple[torch.Tensor, ...],
        *,
        fused: bool,
    ) -> bool:
        tensor = Plan._view(accumulator, slot)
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
        for kind, index, total, count, slot in self._schedule:
            if kind in (OPEN, TAKE_OVER, ADD):
                times = f" x{count}" if count != 1 else ""
                fused = " fused" if index in self._fused else ""
                into = f"#{total}{list(slot) if slot else ''}"
                accumulates[index].append(f"{kind} {into}{times}{fused}")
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
        adds: list[list[tuple[tuple[int, int, Slot], int, Entry]]] = [
            [] for _ in self._nodes
        ]
        for total, order in self._orders.items():
            for entry in order:
                key = self._add_key(total, entry)
                adds[key[0]].append((key[1:], total, entry))
        schedule: list[_Step] = []
        for index in range(len(self._nodes)):
            if index not in self._fused:
                schedule.append((COMPUTE, index, -1, 0, ()))
            for _, total, (term, slot) in sorted(adds[index]):
                kind = ADD
                if (term, slot) == self._orders[total][0]:
                    taken = self._takeovers.get(total) == term
                    kind = TAKE_OVER if taken else OPEN
                count = self._counts[total][(term, slot)]
                schedule.append((kind, term, total, count, slot))
            schedule.extend((FREE, freed, -1, 0, ()) for freed in self._frees[index])
        return schedule

    def _add_key(self, total: int, entry: Entry) -> tuple[int, int, int, Slot]:
        term, slot = entry
        rank = 2 if term in self._deferred else int(term in self._fused)
        return self._times.get((term, total), term), rank, term, slot

    def _ordered(self, total: int) -> list[Entry]:
        return sorted(self._counts[total], key=lambda e: self._add_key(total, e))

    def _flatten(self) -> None:
        readers = Counter(
            operand for arguments in self._arguments for operand in set(flat(arguments))
        )
        requested = set(self._outputs.values())
        absorbed: set[int] = set()
        flattened: dict[int, dict[Entry, int]] = {}
        for index, counts in sorted(self._counts.items()):
            merged: Counter[Entry] = Counter()
            for (term, slot), count in counts.items():
                if term in flattened and readers[term] == 1 and term not in requested:
                    absorbed.add(term)
                    for (inner, inner_slot), inner_count in flattened[term].items():
                        merged[(inner, inner_slot + slot)] += count * inner_count
                else:
                    merged[(term, slot)] += count
            flattened[index] = dict(sorted(merged.items()))
        kept = [index for index in range(len(self._nodes)) if index not in absorbed]
        renumbered = {old: new for new, old in enumerate(kept)}
        self._nodes = [self._nodes[old] for old in kept]
        self._built_by = [self._built_by[old] for old in kept]
        self._axes_after = {
            renumbered[total]: axes
            for total, axes in self._axes_after.items()
            if total not in absorbed
        }
        self._counts = {
            renumbered[total]: {
                (renumbered[term], slot): count
                for (term, slot), count in counts.items()
            }
            for total, counts in flattened.items()
            if total not in absorbed
        }
        self._arguments = [
            (("terms", tuple(dict.fromkeys(term for term, _ in self._counts[new]))),)
            if new in self._counts
            else Plan._renumbered(self._arguments[old], renumbered)
            for new, old in enumerate(kept)
        ]
        self._leaves = {renumbered[i]: t for i, t in self._leaves.items()}
        self._outputs = {r: renumbered[i] for r, i in self._outputs.items()}

    @staticmethod
    def _renumbered(arguments: Arguments, renumbered: Mapping[int, int]) -> Arguments:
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

    def _find_deferred(self) -> frozenset[int]:
        last_reads = {
            self._last_read(operand, {})
            for operand in range(len(self._nodes))
            if self._freeable(operand)
        }
        return frozenset(term for term in self._fused if term not in last_reads)

    def _find_times(self) -> dict[tuple[int, int], int]:
        times: dict[tuple[int, int], int] = {}
        for term in self._fused - self._deferred:
            for total in self._readers[term]:
                times[(term, total)] = max(self._operands[term])
        for total, counts in self._counts.items():
            opened = min(
                (
                    times.get((term, total), term)
                    for term, _ in counts
                    if term not in self._deferred
                ),
                default=total - 1,
            )
            for term, _ in counts:
                if term in self._deferred:
                    times[(term, total)] = max(opened, *self._operands[term])
        return times

    def _find_takeovers(self) -> dict[int, int]:
        requested = set(self._outputs.values())
        takeovers: dict[int, int] = {}
        for total, counts in self._counts.items():
            entries = self._orders[total]
            first, slot = entries[0]
            if (
                len(entries) > 1
                and not slot
                and counts[entries[0]] == 1
                and first not in self._fused
                and first not in requested
                and first not in takeovers.values()
                and isinstance(self._nodes[first], Operation)
                and all(
                    self._held_until(first, reader) < self._time(total, entries[1])
                    for reader in self._readers[first]
                    if reader != total
                )
            ):
                takeovers[total] = first
        return takeovers

    def _time(self, total: int, entry: Entry) -> int:
        return self._times.get((entry[0], total), entry[0])

    def _held_until(self, term: int, reader: int) -> int:
        counts = self._counts.get(reader)
        if counts is None:
            return self._read_time(reader, self._times)
        entries = self._orders[reader]
        first = entries[0]
        if first == (term, ()) and counts[first] == 1 and len(entries) > 1:
            return self._time(reader, entries[1])
        return term

    def _synchronize(self) -> None:
        device = self._mesh.device
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elif device.type == "mps":
            torch.mps.synchronize()

    def _read(self, index: int) -> None:
        node = self._nodes[index]
        if isinstance(node, Geometry):
            self._leaves[index] = node.read(self._mesh)
        elif isinstance(node, Constant):
            self._leaves[index] = torch.tensor(
                node.value, dtype=self._mesh.dtype, device=self._mesh.device
            )

    def _last_reads(self) -> list[list[int]]:
        frees: list[list[int]] = [[] for _ in self._nodes]
        for index in range(len(self._nodes)):
            if self._freeable(index):
                frees[self._last_read(index, self._times)].append(index)
        return frees

    def _freeable(self, index: int) -> bool:
        return (
            isinstance(self._nodes[index], Operation)
            and index not in self._outputs.values()
            and index not in self._fused
        )

    def _last_read(self, index: int, times: Mapping[tuple[int, int], int]) -> int:
        return max(
            (
                self._read_time(reader, times)
                for reader in self._readers[index]
                if reader not in self._counts
            ),
            default=index,
        )

    def _read_time(self, reader: int, times: Mapping[tuple[int, int], int]) -> int:
        if reader not in self._fused:
            return reader
        return max(
            times.get((reader, total), reader) for total in self._readers[reader]
        )

    def _label(self, index: int) -> str:
        node = self._nodes[index]
        counts = self._counts.get(index)
        if counts is None:
            parts = [f"#{operand}" for operand in self._operands[index]]
        else:
            parts = [
                f"#{term}{list(slot) if slot else ''}"
                + (f" x{count}" if count != 1 else "")
                for (term, slot), count in counts.items()
            ]
        parts += [f"{name}={Plan._format(value)}" for name, value in parameters(node)]
        return f"{type(node).__name__}({', '.join(parts)})"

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
