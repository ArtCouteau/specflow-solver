---
Status: accepted, amended by ADR-0018
---

# Tests cover benchmarks and physics only

The tests check two things: that the code solves its problems, against the analytical solutions of the 1D diffusion and the 2D Taylor-Green vortex, the Incompact3d reference of the 3D Taylor-Green vortex at Re 1600 and our own $32^3$ run at Re 100 in `data/taylor_green_3d_32.dat`; and that each operation, composite and term computes what it should, against a closed form, a conservation law or an identity. Four structural checks that catch mistakes in a new term stay in `tests/test_term_invariants.py`, parametrized over what they apply to: no operation, term or run modifies its operands or argument, every derivative of a Nyquist mode is zero, a field passed as both factors is transformed once, and a stochastic process is frozen over the stages of a step and advanced once after it. One resume of the forced HIT case, one comparison of the offline and online passes and the repository's comment and ASCII check stand for the rest. There are no tests that bad input is refused, of shapes, axis order, devices or dtypes, which surface as PyTorch errors, of the output files, logs and plan bookkeeping, or of edge cases; the checks in the code stay. The suite had grown to 624 tests in CI, most of them on plumbing, which slowed every change to the code without guarding the science.
