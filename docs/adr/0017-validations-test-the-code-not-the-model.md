# Validations test the code, not the model

A validation asserts convergence toward a reference rather than a match on one mesh: the Taylor-Green vortex against Incompact3d at Re 1250, and Smagorinsky's closure against the decaying grid turbulence of Comte-Bellot and Corrsin, with Lilly's $C = 0.17$ and width $\Delta = \pi / \kappa_\text{max}$. Rejected: asserting that the closure beats the run without a model on Taylor-Green, which fails because of the model, not the code.
