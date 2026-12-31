# Tests cover benchmarks, physics and reproducibility only

A test compares with an analytical solution, a reference or a benchmark, checks a conservation law, a budget or an identity, or checks reproducibility (a resumed run, a seeded draw, an offline pass); an operation has no test of its own, and there are no tests of plumbing, refused input, shapes, devices or edge cases. Tiers follow cost: `fast` on every commit, `full` on every push, `validation` by hand on large meshes. The suite grew three times to hundreds of tests on plumbing, which slowed every change without guarding the science.
