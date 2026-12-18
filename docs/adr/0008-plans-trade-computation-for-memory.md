# Plans trade computation for memory

A plan precomputes nothing when built, computes a node whole or one component at a time when its readers allow it, and accumulates every `Total` in place, the only operation that writes in place; every other operation stays pure. Otherwise forced HIT with a stress closure did not fit at $512^3$ on an 80 GB GPU, as each plan held its own copy of the geometry and built order-2 tensors whole. Nothing declares a field's order (ADR-0003). Rejected: a run-time field wrapper with hand-fused operations, which hides the work from the plan and does not compose.
