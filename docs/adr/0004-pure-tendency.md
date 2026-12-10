---
Status: accepted, amended by ADR-0018
---

# The tendency is a pure function of the state

Equations build their tendency from the state passed in, `(state, time) -> tendency`, as an expression graph of the state and the time (ADR-0018), and terms never keep a reference to the state's tensors. The integrator owns no buffers either: its step is one graph, whose plan allocates each intermediate and frees it after its last reader, and it replaces the state with the outputs of the step rather than updating it in place. On `add-tensor-wrappers`, terms bound the solution tensor at construction and the integrator overwrote it in place at every stage, which made integrating-factor schemes, step rejection, testing one term and post-processing a stored snapshot awkward. Values that persist from step to step, such as forcing's, belong to a stochastic process rather than to a term (ADR-0014), frozen over the stages of a step and advanced once after it, so the tendency stays pure within a step; the v1 code instead advanced its forcing at every new stage time.
