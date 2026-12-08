---
Status: accepted, amended by ADR-0018 and ADR-0021
---

# Interfaces are abstract base classes

Every interface, the term kinds, the decomposition, the integrator, the time-step controller, and the operation and the composite of an expression graph (ADR-0018), is an `abc.ABC` whose methods and properties are `@abstractmethod`s, with a docstring as their only body. `Expression`, the base of every node of a graph, is the one base with no abstract member: a plain frozen dataclass carrying the arithmetic, since a leaf implements nothing. Stage 1 used `typing.Protocol`s, but every implementation inherited its protocol explicitly anyway, so structural typing bought nothing, and a missing method failed only deep in a run. An abstract base class fails at instantiation, and `isinstance` against a term kind works without `runtime_checkable`. Ruff bans `typing.Protocol` and `typing.runtime_checkable` (TID251) and selects B024 and B027, and pyright makes `reportImplicitOverride` an error, so the pattern and `@override` are checked mechanically.
