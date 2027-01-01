# Terms are physics-agnostic hierarchies of forms

Each term is an abstract class and each of its forms a subclass (`Advection`, `AdvectionDivergenceFormVector`); a term transforms, dealiases and differentiates, and takes every physical formula from the `physics` package, so a formula is defined once for terms, diagnostics and hand calculations. Imports go one way: `graph`, then `numerics`, which knows no physics, then `physics`, then the terms. A closure's infinite-shear viscosity stays in `Diffusion`, where the integrating factor treats it exactly, rather than in the closure.
