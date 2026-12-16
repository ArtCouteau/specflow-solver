---
Status: accepted, amended by ADR-0030, ADR-0033 and ADR-0034
---

# Output files and their datasets are named after the code

A run's directory holds `snapshot_<index>.h5`, with a six-digit index, and one file per time series, `<name>.h5` such as `time_series.h5` or `planes.h5`, which the online pass fills with `time`, `step` and each request under its name, one row per output time of that time series (ADR-0017), with its interval as the attribute `interval`, so that a resume with another interval is refused, each cut back on resume to the step of the latest snapshot; the window statistic adds `time_statistics.h5`, built from the time series or the snapshots. In a snapshot, each kind of content has its own top-level group, `state/<variable>` and `stochastic_processes/<name>/<key>`, written by the run, and `diagnostics/<name>`, filled by the offline pass, and every name below a group is the code's own name, as given in the case script. So a reader finds any dataset from the case script alone, the window statistic averages chosen names of the time series or of `diagnostics/`, and a stochastic process is never mistaken for a variable. Stochastic processes live in the snapshot of their output time rather than in a separate restart file, so every snapshot is a restart point.
