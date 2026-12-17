# Fields are plain tensors

Fields are plain `torch.Tensor`s with no wrapper, no kind (a type tag of rank or space) and no runtime check of rank, space or dtype: a name, a layout convention and a docstring say what a tensor holds. Rejected: typed wrappers and kinds, tried twice, which multiplied classes combinatorially, needed re-wrapping everywhere and still let the bugs that mattered through.
