# Coding standards

The judgement rules a review enforces. The mechanical rules are checked by the hooks in `.pre-commit-config.yaml` and by CI: ruff (PEP 8, naming, Google docstrings), ruff format, strict pyright, and `scripts/check_source.py` (no comments, ASCII-only sources).

## Design

- Explicit dependencies through constructors; no global context. Module loggers (`logging.getLogger(__name__)`) are the only accepted global; the library configures only the `specflow` logger, and only when asked (`specflow.logs.configure_logging`), and adds no handler on import. Cases call it and log under the `specflow` hierarchy.
- What the primitive operations can express is a Composite of them, never a public helper function on tensors.
- A private helper serving one class is a private (static) method of that class; a helper shared by several classes stays a module-level private function.
- An interface is an abstract base class (`abc.ABC` with `@abstractmethod`s); an implementation inherits its base explicitly and marks its methods `@override`.
- A composite takes the spectral variable when it differentiates or reduces it, and otherwise the physical field it is a pointwise function of, such as `DissipationPhysical(strain_rate_tensor_physical)` or `KineticEnergy(velocity_spectral)`.

## Names

- The names given to variables, stochastic processes and their keys, and diagnostics are snake_case (`velocity`, `forcing`, `kinetic_energy`). They become the group and dataset names of the outputs (`docs/adr/0009-output-file-layout.md`), so they are never empty and never hold a `/`. Nothing checks this at run time; a review does.
- An operation whose computation differs by order has one class per order, named kind first, then `Scalar` or `Vector` (`RmsScalar`, `RmsVector`); an operation whose one body serves both orders keeps one class with no suffix (`Gradient`). See `docs/adr/0020-operations-split-by-order-only-where-the-computation-differs.md`.

## Tensors

- Plain `torch.Tensor`s. Spatial axes last, component axes just before them, leading axes free, except on variables, which are scalars or vectors and carry none.
- Component indices count from the last component axis: `(j,)` on a tensor gives its column, `(i, j)` the last two axes, and leading axes stay free.
- No kinds and no runtime checks of a tensor's rank or space: the name, a `torch.Tensor` hint and the docstring carry them (ADR-0003).
- Field names end with their space: `_spectral` or `_physical`. State keys are bare variable names.
- In-place operations wherever possible, on tensors the function allocated itself; never modify an argument, except an output tensor passed for that purpose (an `out_*` parameter). A run never overwrites the tensors it is given, and the tensor of a capture is written only by the object that owns it (`docs/adr/0022-leaves-are-arguments-captures-geometry-or-constants.md`).
- N is even, float64 is the default precision, and every mesh array is on the mesh's device and, but for the integer wavenumbers, in its dtype.

## Tests

- A test compares with a benchmark, or checks the physics against a conservation law, a budget, an identity or a closed-form flow (`docs/adr/0016-tests-cover-benchmarks-and-physics.md`). An operation has no test of its own; a new term joins the physical checks it should satisfy. No tests of refused input, shapes, devices, dtypes, output plumbing or edge cases.

## Docstrings

- Google-style, kept tight, with math in inline TeX following the conventions of `NOTATION.md`; see `docs/adr/0007-tight-docstrings-with-inline-tex.md`.

## Typing

- Typing gaps in torch or h5py are handled in the pyright configuration, never inline.
