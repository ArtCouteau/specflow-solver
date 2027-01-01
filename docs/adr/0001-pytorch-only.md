# PyTorch is the only array backend

Specflow is written against PyTorch alone, which every earlier generation and the distributed prototype already used. Rejected: the JAX rewrite, whose useful ideas (a frozen mesh, axes counted from the end) were ported instead.
