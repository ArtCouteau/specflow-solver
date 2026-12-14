---
Status: accepted, amended by ADR-0018, ADR-0021, ADR-0022 and ADR-0028
---

# Interfaces are abstract base classes

Every interface, the term kinds, the decomposition, the integrator, the time-step limiter, and the operation, the composite and the geometry of an expression graph (ADR-0018, ADR-0022), is an `abc.ABC` whose methods and properties are `@abstractmethod`s, with a docstring as their only body. `Expression`, the base of every node of a graph, and `Leaf`, the base of the nodes with no operands, are the only bases with no abstract member: plain frozen dataclasses, the first carrying the arithmetic, since an argument, a capture and a constant implement nothing. ADR-0028 adds `ComponentwiseOperation`, a third base with no abstract member, since the plan applies its rule. Stage 1 used `typing.Protocol`s, but every implementation inherited its protocol explicitly anyway, so structural typing bought nothing, and a missing method failed only deep in a run. An abstract base class fails at instantiation, and `isinstance` against a term kind works without `runtime_checkable`. Ruff bans `typing.Protocol` and `typing.runtime_checkable` (TID251) and selects B024 and B027, and pyright makes `reportImplicitOverride` an error, so the pattern and `@override` are checked mechanically.
