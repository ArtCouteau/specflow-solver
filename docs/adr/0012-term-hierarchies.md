---
Status: accepted, amended by ADR-0019 and ADR-0018
---

# Each kind of term is a hierarchy of forms

A kind of term is an abstract class owning what its forms share: its name, its constructor and its `reads`. Each form is a subclass adding only its `contribution`, an expression of the state and the time, or its `multiplier`, an expression that reads no input, for a linear term (ADR-0018), and each kind has its own module in the terms package. Advection comes first: `Advection`, with `AdvectionDivergenceForm`, $-\partial_j (u_i u_j)$ for the velocity and $-\partial_j (u_j \theta)$ for a scalar, and rotational and convective forms to come. Diffusion and the stress closures, such as Smagorinsky or a generalized Newtonian viscosity, take the same shape as they gain forms, so a case script names the form it uses while the outputs keep the kind's name. Dealiasing serves the quadratic products of advection only: `product` takes exactly two factors, since the 2/3 rule is exact for nothing else, and a field passed as both is transformed once: `product` builds an expression in which the two transforms are equal and merge.
