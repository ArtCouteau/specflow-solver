---
Status: accepted, supersedes ADR-0008
---

# Diagnostics are computed offline, by hand, from the snapshots

A run computes no diagnostic: it writes snapshots of the state and the stochastic processes, and the offline pass, a loop the case writes over the snapshots, calls the `processing` functions on each and writes the results into it under `diagnostics/<name>`; the time series and the window statistic are built from those. Diagnostics fixed before the run meant rerunning for a forgotten one and keeping the time series in step with the snapshots on resume; now a forgotten one is another pass, resume depends only on the state, and diagnostics exist only at output times. What is stored is still what averages linearly, as in ADR-0008: raw moments $\langle f^p \rangle$ and counts over fixed bin edges, standardized moments and densities being formed after averaging. A catalogue of composable diagnostics, a graph of expressions with kinds, replacements and a plan (#46, #59), was dropped: it cost more code than it saved, and with diagnostics run only at output times there is nothing to schedule, so a diagnostic is one line calling a `processing` function and a shared intermediate is a local variable of the loop.
