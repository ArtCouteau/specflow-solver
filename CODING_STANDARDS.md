# Coding standards

The judgement rules a review enforces. The mechanical rules are checked by the hooks in `.pre-commit-config.yaml` and by CI: ruff (PEP 8, naming, Google docstrings), ruff format, strict pyright, and `scripts/check_source.py` (no comments, ASCII-only sources).

## Design

- Explicit dependencies through constructors; no global context. Module loggers (`logging.getLogger(__name__)`) are the only accepted global; the library never configures logging.
- An interface is an abstract base class (`abc.ABC` with `@abstractmethod`s); an implementation inherits its base explicitly and marks its methods `@override`.

## Tensors

- Plain `torch.Tensor`s. Spatial axes last, component axes just before them, leading axes free.
- Field names end with their space: `_spectral` or `_physical`. State keys are bare variable names.
- In-place operations wherever possible, on tensors the function allocated itself; never modify an argument, except an output tensor passed for that purpose (an `out_*` parameter).
- N is even, float64 is the default precision, and every mesh array is in the mesh's dtype and device.

## Docstrings

- Google-style, kept tight, with math in inline TeX following the conventions of `NOTATION.md`; see `docs/adr/0007-tight-docstrings-with-inline-tex.md`.

## Typing

- Typing gaps in torch or h5py are handled in the pyright configuration, never inline.
