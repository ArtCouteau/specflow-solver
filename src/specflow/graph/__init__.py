"""The computation graph: expressions, the plans that evaluate them and the state."""

from specflow.graph.expressions import total
from specflow.graph.state import TIME, State

__all__ = ["TIME", "State", "total"]
