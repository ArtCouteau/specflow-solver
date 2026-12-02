"""The plan computing requested diagnostics, each node once per output time.

Resolution merges equal subexpressions, applies the table of replacements in one pass,
orders the graph depth-first from each requested diagnostic in turn and counts the
consumers of every node. Evaluation computes the nodes in that order and releases each
after its last consumer, keeping the requested diagnostics.
"""

import dataclasses
from collections.abc import Mapping, Sequence
from typing import override

import torch

from specflow.catalogue.base import Context, Diagnostic, Profile
from specflow.catalogue.leaves import Constant, Contribution, Variable
from specflow.catalogue.replacements import REPLACEMENTS
from specflow.equation import Equation
from specflow.mesh import Mesh
from specflow.terms import LinearTerm, NonlinearTerm


class Plan:
    """The evaluation order of requested diagnostics, by name.

    Its string is the plan logged when a run starts: one line per node, with the
    nodes it reads, its consumers, the names it is requested under and the
    expression it replaces.
    """

    def __init__(
        self,
        order: Sequence[Diagnostic],
        inputs: Mapping[Diagnostic, tuple[Diagnostic, ...]],
        requested: Mapping[str, Diagnostic],
        replaced: Mapping[Diagnostic, Diagnostic],
    ) -> None:
        self._order = tuple(order)
        self._inputs = dict(inputs)
        self._requested = dict(requested)
        self._replaced = dict(replaced)
        self._kept = set(requested.values())
        self._consumers = {node: 0 for node in order}
        for node in order:
            for read in self._inputs[node]:
                self._consumers[read] += 1

    @property
    def uses_shells(self) -> bool:
        """Whether a node is a profile, so that the shells are written with it."""
        return any(isinstance(node, Profile) for node in self._order)

    def evaluate(self, context: Context) -> dict[str, torch.Tensor]:
        """Return the value of each requested diagnostic, by name."""
        values: dict[Diagnostic, torch.Tensor] = {}
        remaining = dict(self._consumers)
        for node in self._order:
            reads = self._inputs[node]
            values[node] = node.compute([values[read] for read in reads], context)
            for read in reads:
                remaining[read] -= 1
                if not remaining[read] and read not in self._kept:
                    del values[read]
        return {name: values[node] for name, node in self._requested.items()}

    @override
    def __str__(self) -> str:
        index = {node: number for number, node in enumerate(self._order)}
        names: dict[Diagnostic, list[str]] = {}
        for name, node in self._requested.items():
            names.setdefault(node, []).append(name)
        lines = [
            f"plan of {len(self._order)} nodes for {len(self._requested)} diagnostics:"
        ]
        for node in self._order:
            reads = [f"#{index[read]}" for read in self._inputs[node]]
            line = f"  #{index[node]} {_label(node, reads)}"
            consumers = self._consumers[node]
            if consumers:
                line += f", {consumers} consumer{'s' if consumers > 1 else ''}"
            if node in names:
                line += f" -> {', '.join(names[node])}"
            if node in self._replaced:
                line += f", replacing {_outline(self._replaced[node])}"
            lines.append(line)
        return "\n".join(lines)


def resolve(
    requests: Mapping[str, Diagnostic], equations: Sequence[Equation], mesh: Mesh
) -> Plan:
    """Return the plan of requested diagnostics, by name, over the equations.

    Raises:
        ValueError: A diagnostic reads a variable that no equation evolves, or the
            contribution of a term that no equation holds, or has a parameter that
            does not fit the mesh.
    """
    resolved: dict[Diagnostic, Diagnostic] = {}
    inputs: dict[Diagnostic, tuple[Diagnostic, ...]] = {}
    order: list[Diagnostic] = []
    replaced: dict[Diagnostic, Diagnostic] = {}

    def visit(expression: Diagnostic, name: str) -> Diagnostic:
        if expression in resolved:
            return resolved[expression]
        _check_leaf(expression, name, equations)
        misfits = expression.misfits(mesh)
        if misfits:
            raise ValueError(f"diagnostic {name!r}: {'; '.join(misfits)}")
        node = _replace(expression, equations)
        resolved[expression] = node
        if node is not expression:
            replaced.setdefault(node, expression)
        if node not in inputs:
            inputs[node] = tuple(visit(read, name) for read in node.inputs)
            order.append(node)
        return node

    requested = {name: visit(request, name) for name, request in requests.items()}
    return Plan(order, inputs, requested, replaced)


def constants(expression: Diagnostic) -> dict[str, float]:
    """Return the constants an expression was given, by the input they were passed as.

    Raises:
        ValueError: Two constants of one name have different values.
    """
    found: dict[str, float] = {}
    if not dataclasses.is_dataclass(expression):
        return found
    for field in dataclasses.fields(expression):
        value = getattr(expression, field.name)
        nested: dict[str, float] = {}
        if isinstance(value, Constant):
            nested = {field.name: value.value}
        elif isinstance(value, Diagnostic):
            nested = constants(value)
        for name, number in nested.items():
            if name in found and found[name] != number:
                raise ValueError(
                    f"constant {name!r} is given both {found[name]} and {number}"
                )
            found[name] = number
    return found


def _replace(expression: Diagnostic, equations: Sequence[Equation]) -> Diagnostic:
    for replacement in REPLACEMENTS:
        cheaper = replacement(expression, equations)
        if cheaper is not None:
            return cheaper
    return expression


def _check_leaf(
    expression: Diagnostic, name: str, equations: Sequence[Equation]
) -> None:
    if isinstance(expression, Variable):
        if all(equation.variable != expression.name for equation in equations):
            raise ValueError(
                f"diagnostic {name!r} reads the variable {expression.name!r}, "
                f"which no equation evolves"
            )
    if isinstance(expression, Contribution):
        term = expression.term
        if all(held is not term for equation in equations for held in equation.terms):
            raise ValueError(
                f"diagnostic {name!r} reads the contribution of a term "
                f"{term.name!r}, which no equation holds"
            )


def _label(node: Diagnostic, reads: Sequence[str]) -> str:
    arguments = list(reads)
    if dataclasses.is_dataclass(node):
        for field in dataclasses.fields(node):
            value = getattr(node, field.name)
            if not field.compare or isinstance(value, Diagnostic):
                continue
            if isinstance(value, LinearTerm | NonlinearTerm):
                arguments.append(f"{field.name}={value.name}")
            else:
                arguments.append(f"{field.name}={value!r}")
    return f"{type(node).__name__}({', '.join(arguments)})"


def _outline(expression: Diagnostic) -> str:
    reads = [_outline(read) for read in expression.inputs]
    return _label(expression, reads)
