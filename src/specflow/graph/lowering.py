"""The nodes of a plan: requests expanded, merged and split into components."""

from collections import Counter
from collections.abc import Iterator, Mapping
from dataclasses import fields, replace
from itertools import product
from typing import cast

from specflow.graph.expressions import (
    Capture,
    Component,
    ComponentwiseOperation,
    ComponentwiseReduction,
    Composite,
    Constant,
    Expression,
    Leaf,
    Multiply,
    Operation,
    Stack,
    StructuralOperation,
    Total,
)
from specflow.mesh import Mesh

type Node = Leaf | Operation
type Slot = tuple[int, ...]
type Entry = tuple[int, Slot]
type Arguments = tuple[tuple[str, int | tuple[int, ...]], ...]


class NodeTable:
    """Nodes in the order they are added, equal ones merged into the first."""

    def __init__(self) -> None:
        self.nodes: list[Node] = []
        self.arguments: list[Arguments] = []
        self.counts: dict[int, dict[Entry, int]] = {}
        self.axes_after: dict[int, int] = {}
        self.built_by: list[str] = []
        self._indices: dict[object, int] = {}

    def add(self, node: Node, arguments: Arguments, built_by: str) -> int:
        """Return the index of the node, sorting the factors of a product."""
        if isinstance(node, Multiply):
            a, b = sorted(flat(arguments))
            arguments = (("a", a), ("b", b))
        key: object = node
        if not isinstance(node, Capture):
            key = (type(node), arguments, parameters(node))
        return self._add(key, node, arguments, built_by)

    def add_total(
        self,
        node: Total,
        entries: Mapping[Entry, int],
        built_by: str,
        axes_after: int,
    ) -> int:
        """Return the index of the `Total` adding each term into its slot, counted.

        A slot's axes sit just before the last ``axes_after`` axes of the sum.
        """
        counts = dict(sorted(entries.items()))
        terms = tuple(dict.fromkeys(term for term, _ in counts))
        key = (Total, tuple(counts.items()), axes_after)
        index = self._add(key, node, (("terms", terms),), built_by)
        self.counts.setdefault(index, counts)
        self.axes_after.setdefault(index, axes_after)
        return index

    def operands(self, index: int) -> tuple[int, ...]:
        """Return the indices of the node's operands, in the order of its fields."""
        return flat(self.arguments[index])

    def _add(self, key: object, node: Node, arguments: Arguments, built_by: str) -> int:
        index = self._indices.get(key)
        if index is None:
            index = len(self.nodes)
            self._indices[key] = index
            self.nodes.append(node)
            self.arguments.append(arguments)
            self.built_by.append(built_by)
        return index


class Lowering:
    """The nodes of named requests, each computed whole or by components, never both.

    A whole reader of a split node gets its components stacked into a `Total`, when
    each of its known component axes has one entry per dimension.
    """

    def __init__(self, requests: Mapping[str, Expression], mesh: Mesh) -> None:
        self._mesh = mesh
        self._source = NodeTable()
        self._visited: dict[int, tuple[Expression, int]] = {}
        requested = {
            request: self._visit(expression, "")
            for request, expression in requests.items()
        }
        self._axes = self._lower_bounds()
        self._splitting: dict[int, bool] = {}
        self._enumerable: dict[int, bool] = {}
        self._after: dict[int, int] = {}
        self._marked: set[int] = set()
        while True:
            self.table = NodeTable()
            self._whole: dict[int, int] = {}
            self._parts: dict[tuple[int, Slot], int] = {}
            self._computed_whole: set[int] = set()
            self._resolved: set[int] = set()
            self.outputs = {
                request: self._realize(index) for request, index in requested.items()
            }
            conflicts = self._computed_whole & self._resolved
            if not conflicts:
                break
            self._marked |= conflicts

    def _visit(self, expression: Expression, built_by: str) -> int:
        seen = self._visited.get(id(expression))
        if seen is not None:
            return seen[1]
        if isinstance(expression, Component) and not expression.index:
            index = self._visit(expression.field, built_by)
        elif isinstance(expression, Composite):
            expanded = expression.expand(self._mesh)
            index = self._visit(expanded, type(expression).__name__)
        elif isinstance(expression, Total):
            entries = Counter(
                (self._visit(term, built_by), ()) for term in expression.terms
            )
            index = self._source.add_total(expression, entries, built_by, 0)
        elif isinstance(expression, Operation | Leaf):
            arguments = tuple(
                (
                    field,
                    self._visit(operand, built_by)
                    if isinstance(operand, Expression)
                    else tuple(self._visit(o, built_by) for o in operand),
                )
                for field, operand in operand_fields(expression)
            )
            index = self._source.add(expression, arguments, built_by)
        else:
            raise TypeError(
                f"{expression!r} is neither a leaf, an operation nor a composite"
            )
        self._visited[id(expression)] = (expression, index)
        return index

    def _lower_bounds(self) -> list[int]:
        axes: list[int] = []
        probed: dict[int, int] = {}
        changed = True
        while changed:
            changed = False
            index = 0
            while index < len(self._source.nodes):
                axes.extend([0] * (len(self._source.nodes) - len(axes)))
                changed |= self._probe(index, axes, probed)
                axes.extend([0] * (len(self._source.nodes) - len(axes)))
                bounds = ((index, self._raised(index, axes)),)
                for node, bound in (*bounds, *self._required(index, axes)):
                    if bound > axes[node]:
                        axes[node] = bound
                        changed = True
                index += 1
        return axes

    def _probe(self, index: int, axes: list[int], probed: dict[int, int]) -> bool:
        node = self._source.nodes[index]
        if not isinstance(node, StructuralOperation):
            return False
        length = max(axes[index], 1)
        if probed.get(index, 0) >= length:
            return False
        probed[index] = length
        expression = node.component((0,) * length, self._mesh)
        self._visit(expression, self._source.built_by[index])
        return True

    def _raised(self, index: int, axes: list[int]) -> int:
        node = self._source.nodes[index]
        operands = [axes[operand] for operand in self._source.operands(index)]
        if isinstance(node, Component):
            return max(operands[0] - len(node.index), 0)
        if isinstance(node, Stack):
            return 1 + max(operands)
        if isinstance(node, StructuralOperation):
            return node.axes(tuple(operands))
        if isinstance(node, ComponentwiseOperation):
            return max(operands, default=0)
        return 0

    def _required(self, index: int, axes: list[int]) -> Iterator[tuple[int, int]]:
        node = self._source.nodes[index]
        operands = self._source.operands(index)
        if isinstance(node, Component):
            yield operands[0], len(node.index) + axes[index]
        elif isinstance(node, Stack):
            yield from ((operand, axes[index] - 1) for operand in operands)
        elif isinstance(node, ComponentwiseOperation) and (
            isinstance(node, Total) or len(operands) == 1
        ):
            yield from ((operand, axes[index]) for operand in operands)

    def _axis_count(self, index: int) -> int:
        while len(self._axes) <= index:
            self._axes.append(self._raised(len(self._axes), self._axes))
        return self._axes[index]

    def _splits(self, index: int) -> bool:
        known = self._splitting.get(index)
        if known is not None:
            return known
        node = self._source.nodes[index]
        operands = self._source.operands(index)
        if isinstance(node, Stack | StructuralOperation):
            splits = True
        elif isinstance(node, Component):
            field = operands[0]
            splits = (
                self._splits(field) and self._axis_count(field) - len(node.index) >= 1
            )
        elif isinstance(node, Total):
            splits = all(self._splits(term) for term in operands)
        elif isinstance(node, ComponentwiseOperation):
            splits = any(self._splits(operand) for operand in operands)
        else:
            splits = False
        self._splitting[index] = splits
        return splits

    def _divided(self, index: int) -> bool:
        return self._splits(index) and index not in self._marked

    def _stackable(self, index: int) -> bool:
        known = self._enumerable.get(index)
        if known is not None:
            return known
        node = self._source.nodes[index]
        operands = self._source.operands(index)
        if isinstance(node, Stack):
            stackable = len(operands) == self._mesh.dimension
        else:
            stackable = all(
                self._stackable(operand)
                for operand in operands
                if self._splits(operand)
            )
        self._enumerable[index] = stackable
        return stackable

    def _axes_after(self, index: int) -> int:
        known = self._after.get(index)
        if known is not None:
            return known
        node = self._source.nodes[index]
        operands = self._source.operands(index)
        if isinstance(node, ComponentwiseReduction):
            after = node.axes_after(self._mesh)
        elif isinstance(node, Constant):
            after = 0
        elif isinstance(
            node, Component | Stack | ComponentwiseOperation | StructuralOperation
        ):
            split = [operand for operand in operands if self._splits(operand)]
            after = max(
                (self._axes_after(operand) for operand in split or operands),
                default=self._mesh.dimension,
            )
        else:
            after = self._mesh.dimension
        self._after[index] = after
        return after

    def _stacked(self, index: int) -> int:
        slots = product(range(self._mesh.dimension), repeat=self._axis_count(index))
        entries = Counter((self._component(index, slot), slot) for slot in slots)
        node = Total((self._source.nodes[index],))
        built_by = self._source.built_by[index]
        return self.table.add_total(node, entries, built_by, self._axes_after(index))

    def _realize(self, index: int) -> int:
        known = self._whole.get(index)
        if known is not None:
            return known
        node = self._source.nodes[index]
        built_by = self._source.built_by[index]
        if self._divided(index):
            if not isinstance(node, Component) and self._stackable(index):
                result = self._stacked(index)
                self._whole[index] = result
                return result
            self._computed_whole.add(index)
        if isinstance(node, Component):
            result = self._component_of(self._source.operands(index)[0], node.index)
        elif isinstance(node, Total):
            entries: Counter[Entry] = Counter()
            for (term, slot), count in self._source.counts[index].items():
                entries[(self._realize(term), slot)] += count
            result = self.table.add_total(
                node, entries, built_by, self._axes_after(index)
            )
        else:
            arguments = tuple(
                (
                    name,
                    self._realize(operand)
                    if isinstance(operand, int)
                    else tuple(self._realize(o) for o in operand),
                )
                for name, operand in self._source.arguments[index]
            )
            if isinstance(node, Stack):
                node = replace(node, axes_after=self._axes_after(index))
            result = self.table.add(node, arguments, built_by)
        self._whole[index] = result
        return result

    def _component_of(self, index: int, component: Slot) -> int:
        if not component:
            return self._realize(index)
        if self._divided(index):
            return self._component(index, component)
        view = Component(self._source.nodes[index], component, self._axes_after(index))
        field = self._realize(index)
        return self.table.add(view, (("field", field),), self._source.built_by[index])

    def _component(self, index: int, component: Slot) -> int:
        known = self._parts.get((index, component))
        if known is not None:
            return known
        self._resolved.add(index)
        node = self._source.nodes[index]
        built_by = self._source.built_by[index]
        operands = self._source.operands(index)
        if isinstance(node, Stack):
            result = self._component_of(operands[component[-1]], component[:-1])
        elif isinstance(node, Component):
            result = self._component_of(operands[0], component + node.index)
        elif isinstance(node, StructuralOperation):
            expression = node.component(component, self._mesh)
            result = self._realize(self._visit(expression, built_by))
        elif isinstance(node, Total):
            entries: Counter[Entry] = Counter()
            for (term, slot), count in self._source.counts[index].items():
                entries[(self._component_of(term, component), slot)] += count
            result = self.table.add_total(
                node, entries, built_by, self._axes_after(index)
            )
        else:
            arguments = tuple(
                (
                    name,
                    self._part(operand, component)
                    if isinstance(operand, int)
                    else tuple(self._part(o, component) for o in operand),
                )
                for name, operand in self._source.arguments[index]
            )
            result = self.table.add(node, arguments, built_by)
        self._parts[(index, component)] = result
        return result

    def _part(self, index: int, component: Slot) -> int:
        if self._splits(index):
            return self._component_of(index, component)
        axes = min(self._axis_count(index), len(component))
        return self._component_of(index, component[len(component) - axes :])


def flat(arguments: Arguments) -> tuple[int, ...]:
    """Return the operand indices of arguments, tuples spread in place."""
    return tuple(
        index
        for _, operand in arguments
        for index in ((operand,) if isinstance(operand, int) else operand)
    )


def operand_fields(
    expression: Expression,
) -> list[tuple[str, Expression | tuple[Expression, ...]]]:
    """Return the fields of an expression that hold its operands."""
    operands: list[tuple[str, Expression | tuple[Expression, ...]]] = []
    for field in fields(expression):
        value: object = getattr(expression, field.name)
        if isinstance(value, Expression):
            operands.append((field.name, value))
        elif expressions := _operand_tuple(value):
            operands.append((field.name, expressions))
    return operands


def parameters(expression: Expression) -> tuple[tuple[str, object], ...]:
    """Return the fields of an expression that are not operands, by name."""
    values = (
        (field.name, getattr(expression, field.name)) for field in fields(expression)
    )
    return tuple(
        (name, value)
        for name, value in values
        if not isinstance(value, Expression) and not _operand_tuple(value)
    )


def _operand_tuple(value: object) -> tuple[Expression, ...]:
    if not isinstance(value, tuple):
        return ()
    items = cast("tuple[object, ...]", value)
    expressions = tuple(item for item in items if isinstance(item, Expression))
    return expressions if len(expressions) == len(items) else ()
