# Coding standards

The judgement rules a review enforces. The mechanical rules are checked by the hooks in `.pre-commit-config.yaml` and by CI: ruff (PEP 8, naming, Google docstrings), ruff format, strict pyright, and `scripts/check_source.py` (no comments, ASCII-only sources).

## Design

- Explicit dependencies through constructors; no global context. Module loggers (`logging.getLogger(__name__)`) are the only accepted global; the library never configures logging.
- An interface is an abstract base class (`abc.ABC` with `@abstractmethod`s); an implementation inherits its base explicitly and marks its methods `@override`.

## Names

- The names given to equations, variables, terms, stochastic processes and their keys, and diagnostics are snake_case (`momentum`, `velocity`, `advection`, `kinetic_energy`). They become the group and dataset names of the outputs (`docs/adr/0009-output-file-layout.md`), so they are never empty and never hold a `/`. Nothing checks this at run time; a review does.

## Tensors

- Plain `torch.Tensor`s. Spatial axes last, component axes just before them, leading axes free.
- No kinds and no runtime checks of a tensor's rank or space: the name, a `torch.Tensor` hint and the docstring carry them (ADR-0003).
- Field names end with their space: `_spectral` or `_physical`. State keys are bare variable names.
- In-place operations wherever possible, on tensors the function allocated itself; never modify an argument, except an output tensor passed for that purpose (an `out_*` parameter).
- N is even, float64 is the default precision, and every mesh array is on the mesh's device and, but for the integer wavenumbers, in its dtype.

## Tests

- A test compares with a benchmark, or checks an operation, composite or term against a closed form, a conservation law or an identity (`docs/adr/0016-tests-cover-benchmarks-and-physics.md`). A new term or operation joins the parameter lists of `tests/test_term_invariants.py`. No tests of refused input, shapes, devices, dtypes, output plumbing or edge cases.

## Docstrings

- Google-style, kept tight, with math in inline TeX following the conventions of `NOTATION.md`; see `docs/adr/0007-tight-docstrings-with-inline-tex.md`.

## Typing

- Typing gaps in torch or h5py are handled in the pyright configuration, never inline.
