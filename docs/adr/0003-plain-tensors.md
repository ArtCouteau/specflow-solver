---
Status: accepted, amended by ADR-0018 and ADR-0020
---

# Fields are plain tensors

Fields are plain `torch.Tensor`s, with no wrapper type, no kind and no runtime check of their rank or space. The `add-tensor-wrappers` branch tried `Field[Rank, Space]` generics, and the catalogue of diagnostics of #46 and #59 tried kinds (`Field[Physical]`, `Field[Spectral]`, `Profile`, `Scalar`, with a class per quantity and space): every result had to be re-wrapped, the classes multiplied combinatorially, and the bugs that mattered still got through. Instead, a name says what a tensor holds and where it lives (`velocity_spectral`, `dissipation_physical`, `dissipation_rate`), as the operands of an operation or a composite are named (ADR-0018); its layout follows one convention (spatial axes last, component axes just before them, leading axes free, except on variables, which are scalars or vectors with no leading axes, as ADR-0020 decides); a signature carries a plain `torch.Tensor` hint; and a tight docstring states what the name cannot. A mistake shows up as a PyTorch error or a wrong plot, which is enough for a research code with a single developer; only the simulation checks the state it starts from against the mesh, once, before the first step, each variable being a scalar or a vector of as many components as the mesh has dimensions.
