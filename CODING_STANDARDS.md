# Coding standards

The judgement rules and preferences a review checks. The mechanical rules are checked by the hooks in `.pre-commit-config.yaml` and by CI: ruff (PEP 8, naming, Google docstrings, no boolean passed by position), ruff format, strict pyright, `scripts/check_source.py` (no comments, ASCII-only sources, no private static methods, private functions below the classes and the public functions, double backticks in docstrings, no docstring body without a formula, and in the tests no bare number but zero as a bound and no tensor comparison without `rtol` and `atol`) and `scripts/check_docs.py` (ADR citations resolve, ADRs stay short). The rules of Commits have their own hooks, which CI does not run.

## Design

- Prefer explicit dependencies through constructors, because a global context hides them (`docs/adr/0015-cases-are-self-contained-scripts.md`). The `specflow` logger (`specflow.logs.logger`) is the only accepted global and the only logger: no module or case keeps one of its own. In the library, prefer configuring it only when asked (`specflow.logs.configure_logging`) and adding no handler on import, because an application that embeds specflow then keeps control of its logging.
- For what the primitive operations can express, prefer a Composite of them over a public helper function on tensors, because a plan then computes an intermediate built twice once, and online and offline diagnostics share one definition (`docs/adr/0006-every-computation-is-an-expression-graph.md`).
- A helper that does not need `self` is a private module function placed below the classes and the public functions, never a private static method.
- An interface is an abstract base class (`abc.ABC` with `@abstractmethod`s), never a `typing.Protocol`, so a missing method fails at instantiation and `isinstance` needs no `runtime_checkable`; an implementation inherits its base explicitly and marks its methods `@override`.
- For an optional capability, prefer its own abstract class, checked with `isinstance`, over a method that returns `None` where the capability is absent, because a class then shows what it can do and no caller has to handle `None`.
- In a composite, prefer taking the spectral variable when it differentiates or reduces it, as `KineticEnergy(velocity_spectral)`, and otherwise the physical field it is a pointwise function of, as `DissipationPhysical(strain_rate_tensor_physical)`, because derivatives and Parseval sums are exact in spectral space while pointwise products belong in physical space, so no transform is repeated.

## Names

- The names given to variables, stochastic processes and their keys, and diagnostics are snake_case (`velocity`, `forcing`, `kinetic_energy`). They become the group and dataset names of the outputs (`docs/adr/0013-one-snapshot-per-output-time.md`), so they are never empty and never hold a `/`. Nothing checks this at run time; a review does.
- A form is named term first, then form (`AdvectionDivergenceFormVector`, `ForcingOrnsteinUhlenbeck`), so the forms of a term sort together; a term with one form keeps its name (`Diffusion`).
- An operation whose computation differs by order has one class per order, named operation first, then `Scalar` or `Vector` (`RmsScalar`, `RmsVector`); an operation whose one body serves both orders keeps one class with no suffix (`Gradient`). A class per order for every operation would double the catalogue with identical bodies.

## Tensors

- Plain `torch.Tensor`s. Spatial axes last, component axes just before them, leading axes free, except on variables, which are scalars or vectors and carry none.
- Component indices count from the last component axis: `(j,)` on a tensor gives its column, `(i, j)` the last two axes, and leading axes stay free.
- No kinds and no runtime checks of a tensor's rank or space: the name, a `torch.Tensor` hint and the docstring carry them (`docs/adr/0003-plain-tensors.md`).
- Field names end with their space: `_spectral` or `_physical`. State keys are bare variable names.
- In-place operations wherever possible, on tensors the function allocated itself; never modify an argument, except an output tensor passed for that purpose (an `out_*` parameter). A run never overwrites the tensors it is given, and the tensor of a capture is written only by the object that owns it (`docs/adr/0007-leaves-are-arguments-captures-geometry-or-constants.md`).
- float64 is the default precision, and every mesh array is on the mesh's device and, but for the integer wavenumbers, in its dtype.

## Outputs

- An undefined ratio written to the outputs (zero variance, zero potential) is 0, masked with a relative tolerance so that round-off is caught too; the writers' check that every value is finite stays without exception.

## Tests

- A test compares with a benchmark, or checks the physics against a conservation law, a budget, an identity or a closed-form flow, or checks reproducibility: a resumed run, a seeded draw, an offline pass (`docs/adr/0016-tests-cover-benchmarks-and-physics.md`). An operation has no test of its own; a new term joins the physical checks it should satisfy. No tests of refused input, shapes, devices, dtypes, output plumbing or edge cases.
- Tests compare tensors with `assert_close`, giving `rtol` and `atol`, and floats with `approx`, each tolerance a named constant; what must be exact is compared with `torch.equal`, and a one-sided bound stays an inequality. A zero tolerance is written `0`. The mesh, the random and Taylor-Green velocities and the round-off comparison come from `tests/fields.py`, unless a test needs another field or another comparison. A test takes its flow from `specflow.physics.flows` rather than writing the formula out again, because the closed forms it compares with already check the flow.
- Tiers follow cost: `fast` on every commit, `full`, the whole suite, on every push, and `validation`, by hand on large meshes.
- Extend an assertion before adding a test, and fold tests that check the same identity: a review counts the tests a branch adds and flags the redundant ones.

## Commits

A commit message says, on a line of its own, what the commit does to the checks and to the results:

| The commit | The line |
|---|---|
| loosens a tolerance in a test module or in `cases/validation.py` | `Tolerance: <reason>` |
| changes, renames or deletes a benchmark in `data/` | `Benchmark: <reason>` |
| changes results | `Results: round-off` or `Results: changed, <reason>` |

- A tolerance is loosened when an `rtol`, `atol`, `rel`, `abs`, `rel_tol`, `abs_tol` or `tolerance` grows, is removed from a comparison that stays, or is added above the library's default. It is also loosened when a constant whose name contains `TOLERANCE`, `ROUND_OFF`, `SLACK`, `STANDARD_ERRORS` or `MAX_ERROR` grows.
- The published references, `data/TGV_Re1250.dat` and `data/comte_bellot_corrsin.dat`, never change.
- A merge needs no `Tolerance` or `Benchmark` line for what one of its parents already holds.
- Without a `Results` line, a commit declares `Results: identical`.

Two hooks check this; `uv run pre-commit install` installs them.

- At commit, a missing `Tolerance` or `Benchmark` line, or a changed reference, is refused.
- At push, every case runs briefly before and after. The push fails when a case no longer runs, or changes more than the largest effect its commits declare. A case that cannot run at the base commit counts as `changed`. To measure beforehand: `scripts/compare_results.py --base <commit>`.

The review covers what the hooks do not see:

- **Tolerances**: one whose constant is renamed, or named without one of the words above, a changed scale that multiplies one, a swapped comparison function, a removed assertion, a changed expected value, a renamed test, an amended commit.
- **Results**: how the time step is chosen (no limiter sets it in a short run, though a wrong target is measured), post-processing, library versions, and every branch but the first in a push of several.

## Docstrings

- One sentence on one line, stating what the name and the signature cannot, module docstrings included: no Args, Returns or Raises sections, and no body, because longer ones drifted into commentary nobody kept true. Only physics may add a body, such as a sign or the split of a viscosity between two terms: it holds the physics alone, with its formula, and is never shortened to fit a line.
- Names take double backticks.
- An `@override` has no docstring of its own.
- Math is inline TeX between `$...$`, following `NOTATION.md`, and only where a formula settles a convention (a normalization, a sign, an index order); prose uses words ("time step", not $\Delta t$). TeX is the notation of the field and GitHub renders it; Unicode math drifted and lacks subscripts.
- Sources are ASCII only, and a docstring with a backslash is a raw string.

## Typing

- Typing gaps in torch or h5py are handled in the pyright configuration, never inline.
