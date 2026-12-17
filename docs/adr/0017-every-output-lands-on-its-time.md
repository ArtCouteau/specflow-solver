---
Status: accepted, amends ADR-0015, amended by ADR-0022 and ADR-0036
---

# Every output lands on its time

Snapshots and every time series have an interval in time, and a run lands on each of their output times: the stops are the union of $k \Delta t$ over the snapshot interval and the interval of each time series, each computed as an index times its interval from time 0 and merged within the landing tolerance, and the simulation shortens a step to reach each one (ADR-0013). A run may keep several time series, each written to its own file under its own name, such as `time_series.h5` for scalars and spectra and `planes.h5` for planes, so a plane can follow a coarser interval than a scalar without a row of one table holding both. Counting steps instead, as the online pass of ADR-0015 did, left the integration alone, but under a CFL time step it sampled unevenly in time, so planes could not be animated at their true spacing and the window statistic averaged unevenly spaced samples; one rule for every output is also easier to read than two.
