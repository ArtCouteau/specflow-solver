---
Status: accepted, restates the rule of ADR-0008 and ADR-0015 under ADR-0018, amended by ADR-0029
---

# Nonlinear quantities are formed after averaging

ADR-0008 and ADR-0015 stored only what averages linearly, and both are superseded, ADR-0018 restating their mechanics but not this rule. A window statistic averages only what is linear in the samples: raw moments $\langle f^p \rangle$, counts over bin edges fixed in advance, spectra, budget spectra and the Reynolds-stress tensor and its spectrum. Every nonlinear function of them, such as standardized moments, probability densities, the turbulence scales and the anisotropy of the Reynolds stresses, is an expression a plan evaluates on captures of the window's means, as the forced HIT case does for $Re_\lambda$ and the derivative skewness. A time mean of an instantaneous skewness, scale or barycentric map is not the skewness, scale or map of the window, and the earlier pipelines that averaged such quantities were wrong. A nonlinear quantity of the window has no standard error from the window statistic, which propagates the error of linear means only.
