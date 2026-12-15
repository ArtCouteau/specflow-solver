---
Status: accepted
---

# The EDQNM estimates count the triads beyond the dealiasing radius

The EDQNM estimates of `physics.triads`, `EdqnmShellToShellTransfer` and `EdqnmModeToModeTransfer`, sum the triads $(k, p, q)$, in which $k$ receives from $p$ through $q$, over every shell and every mode of the mesh, not only those within $\kappa_\text{max}$. The window-mean spectrum is zero beyond $\kappa_\text{max}$, so a triad whose $p$ lies beyond it is a loss of the shell $k$ inside, one whose $k$ lies beyond it is a gain of that shell, and one whose $q$ lies beyond it is nothing; the dealiased simulation has neither, so its measured transfer is zero beyond $\kappa_\text{max}$. The receiving shells and giving bands within $\kappa_\text{max}$ have the same estimate either way: the estimates differ only in the rows and columns beyond it, in the sums of the rows of the resolved shells, and in a negative ring of $H(\kappa|\kappa')$ on the plane $\kappa'_3 = 0$ for $\kappa_\text{max} < |\kappa'| \le |\kappa| + \kappa_\text{max}$. That difference is the energy the closure would send past the cutoff, small when $\kappa_\text{max} \eta$ is large, $\eta$ being the Kolmogorov scale. Rejected: truncating $k$, $p$ and $q$ at $\kappa_\text{max}$, which matches the simulation entry by entry but hides that loss.
