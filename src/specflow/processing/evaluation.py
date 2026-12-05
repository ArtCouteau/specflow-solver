"""The evaluation of named requests of diagnostic functions, in one pass.

A request is a public function of the diagnostic modules, ``MODULES``, an
``Expression`` built by ``apply`` or a ``Variable``. Each parameter of a function
before ``*`` is filled by its name: with an input, then a function, then one conversion
between physical and spectral space, ``x_physical`` from ``x_spectral`` or the
reverse. The operator input, ``field_physical``, ``field_spectral`` or ``spectrum``, is
filled with the argument of ``apply`` instead, and each parameter after ``*`` is an
option, a literal.

A node is an input's name or a function with its operator input and its options, sorted
and with the defaults filled in; its canonical form reads like
``plane(to_physical(velocity_spectral), axis=-1, index=0)``, and equal forms are one
node.
"""

import inspect
import logging
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from types import ModuleType
from typing import Any, override

import torch

from specflow.numerics import averages, distributions, operators, shells
from specflow.physics import energetics, kinematics, scales, spectra
from specflow.processing import contributions

type Function = Callable[..., torch.Tensor]
type Option = int | float | str | bool | tuple[Option, ...]
type Request = Function | Expression | Variable

MODULES = (
    averages,
    kinematics,
    energetics,
    contributions,
    distributions,
    shells,
    spectra,
    scales,
    operators,
)
OPERATOR_INPUTS = frozenset({"field_physical", "field_spectral", "spectrum"})
CONVERSIONS = {"physical": "spectral", "spectral": "physical"}

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Variable:
    """A state variable, read from the input ``<name>_spectral``."""

    name: str


@dataclass(frozen=True)
class Expression:
    """A function applied to an argument, its operator input, with literal options."""

    function: Function
    argument: Request | None
    options: tuple[tuple[str, Option], ...]


def apply(
    function: Function, argument: Request | None = None, **options: Option
) -> Expression:
    """Return ``function`` applied to ``argument`` with literal ``options``.

    With no argument, ``apply`` only sets options.
    """
    return Expression(function, argument, tuple(options.items()))


def variable(name: str) -> Variable:
    """Return the state variable ``name``."""
    return Variable(name)


type _Node = str | _Call


@dataclass(frozen=True)
class _Call:
    function: str
    argument: _Node | None
    options: tuple[tuple[str, object], ...]

    @override
    def __str__(self) -> str:
        arguments = [] if self.argument is None else [str(self.argument)]
        arguments += [f"{name}={value!r}" for name, value in self.options]
        if not arguments:
            return self.function
        return f"{self.function}({', '.join(arguments)})"


@dataclass(frozen=True)
class _Step:
    form: str
    function: Function
    arguments: tuple[str, ...]
    options: dict[str, object]


class Plan:
    """The nodes of named requests, in the order a pass computes and frees them.

    Each node comes just before its first reader, depth first in request order, and is
    dropped after its last reader unless it is an input or a requested output. The plan
    is logged once, when built, at ``log_level``, one line per node with what it frees.

    Raises:
        ValueError: A request is invalid, a name is defined twice across the
            diagnostic modules or a function is named like an input. Nothing about
            tensors is checked.
    """

    def __init__(
        self,
        requests: Mapping[str, Request],
        input_names: Iterable[str],
        *,
        log_level: int = logging.INFO,
    ) -> None:
        self._functions = _namespace()
        self._input_names = frozenset(input_names)
        clashes = sorted(self._input_names & self._functions.keys())
        if clashes:
            raise ValueError(f"inputs named like functions: {', '.join(clashes)}")
        roots = {name: self._node(request) for name, request in requests.items()}
        self._steps: dict[str, _Step] = {}
        self._outputs = {name: self._visit(root) for name, root in roots.items()}
        self._frees = self._last_reads()
        logger.log(log_level, self._description())

    def evaluate(self, inputs: Mapping[str, object]) -> dict[str, torch.Tensor]:
        """Return the value of each request, computed from the inputs."""
        values: dict[str, Any] = dict(inputs)
        for step in self._steps.values():
            arguments = (values[form] for form in step.arguments)
            values[step.form] = step.function(*arguments, **step.options)
            for form in self._frees[step.form]:
                del values[form]
        return {name: values[form] for name, form in self._outputs.items()}

    def _node(self, request: Request) -> _Node:
        if isinstance(request, Variable):
            name = f"{request.name}_spectral"
            if name not in self._input_names:
                raise ValueError(f"variable {request.name!r} has no input {name}")
            return name
        if isinstance(request, Expression):
            argument = (
                None if request.argument is None else self._node(request.argument)
            )
            name = self._name(request.function)
            return self._call(name, argument, dict(request.options))
        return self._call(self._name(request), None, {})

    def _name(self, function: Function) -> str:
        name = function.__name__
        if self._functions.get(name) is not function:
            raise ValueError(
                f"{name!r} is not a public function of the diagnostic modules"
            )
        return name

    def _call(
        self, name: str, argument: _Node | None, options: Mapping[str, object]
    ) -> _Call:
        function = self._functions[name]
        takes_argument = not OPERATOR_INPUTS.isdisjoint(_positional(function))
        if takes_argument and argument is None:
            raise ValueError(f"{name} needs an argument, for its operator input")
        if argument is not None and not takes_argument:
            raise ValueError(f"{name} takes no argument")
        defaults = _options(function)
        unknown = sorted(options.keys() - defaults.keys())
        if unknown:
            raise ValueError(f"{name} has no option {', '.join(unknown)}")
        filled = {**defaults, **options}
        empty = inspect.Parameter.empty
        missing = sorted(o for o, value in filled.items() if value is empty)
        if missing:
            raise ValueError(f"{name} needs the option {', '.join(missing)}")
        for option, value in options.items():
            if not _is_literal(value):
                raise ValueError(
                    f"option {option} of {name} is not a literal: {value!r}"
                )
        return _Call(name, argument, tuple(sorted(filled.items())))

    def _resolve(self, name: str, reader: str) -> _Node:
        if name in self._input_names:
            return name
        if name in self._functions:
            return self._call(name, None, {})
        stem, _, space = name.rpartition("_")
        if space in CONVERSIONS:
            source = f"{stem}_{CONVERSIONS[space]}"
            if source in self._input_names or source in self._functions:
                return self._call(f"to_{space}", self._resolve(source, reader), {})
        raise ValueError(f"nothing named {name!r}, read by {reader}")

    def _visit(self, node: _Node) -> str:
        form = str(node)
        if isinstance(node, str) or form in self._steps:
            return form
        function = self._functions[node.function]
        arguments = tuple(
            self._visit(self._dependency(node, parameter))
            for parameter in _positional(function)
        )
        self._steps[form] = _Step(form, function, arguments, dict(node.options))
        return form

    def _dependency(self, node: _Call, parameter: str) -> _Node:
        if parameter in OPERATOR_INPUTS and node.argument is not None:
            return node.argument
        return self._resolve(parameter, node.function)

    def _last_reads(self) -> dict[str, list[str]]:
        last_readers = {
            form: reader.form
            for reader in self._steps.values()
            for form in reader.arguments
        }
        outputs = set(self._outputs.values())
        frees: dict[str, list[str]] = {form: [] for form in self._steps}
        for form in self._steps:
            if form not in outputs:
                frees[last_readers[form]].append(form)
        return frees

    def _description(self) -> str:
        positions = {form: index for index, form in enumerate(self._steps)}
        digits = len(str(max(len(self._steps) - 1, 0)))
        width = max(map(len, self._steps), default=0)
        lines = [f"evaluation plan of {len(self._steps)} nodes:"]
        for index, form in enumerate(self._steps):
            notes: list[str] = []
            names = [name for name, output in self._outputs.items() if output == form]
            if names:
                notes.append(f"output {', '.join(names)}")
            if self._frees[form]:
                freed = ", ".join(str(positions[freed]) for freed in self._frees[form])
                notes.append(f"frees {freed}")
            line = f"{index:>{digits}}  {form:<{width}}  {'; '.join(notes)}"
            lines.append(line.rstrip())
        return "\n".join(lines)


def evaluate(
    requests: Mapping[str, Request], inputs: Mapping[str, object]
) -> dict[str, torch.Tensor]:
    """Return the value of each request, computed from the inputs in one pass.

    The plan is logged at debug level, so that a loop over snapshots logs it quietly.
    """
    return Plan(requests, inputs.keys(), log_level=logging.DEBUG).evaluate(inputs)


def _namespace() -> dict[str, Function]:
    functions: dict[str, Function] = {}
    for module in MODULES:
        for name, function in _public_functions(module):
            if name in functions:
                raise ValueError(
                    f"{name} is defined twice, in {functions[name].__module__} "
                    f"and {module.__name__}"
                )
            functions[name] = function
    return functions


def _public_functions(module: ModuleType) -> list[tuple[str, Function]]:
    return [
        (name, value)
        for name, value in vars(module).items()
        if not name.startswith("_")
        and inspect.isfunction(value)
        and value.__module__ == module.__name__
    ]


def _positional(function: Function) -> list[str]:
    parameters = inspect.signature(function).parameters.values()
    kinds = (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    return [parameter.name for parameter in parameters if parameter.kind in kinds]


def _options(function: Function) -> dict[str, object]:
    parameters = inspect.signature(function).parameters.values()
    keyword_only = inspect.Parameter.KEYWORD_ONLY
    return {p.name: p.default for p in parameters if p.kind is keyword_only}


def _is_literal(value: object) -> bool:
    if isinstance(value, int | float | str | bool):
        return True
    return isinstance(value, tuple) and all(map(_is_literal, value))
