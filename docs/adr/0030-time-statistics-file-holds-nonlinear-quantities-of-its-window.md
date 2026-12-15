---
Status: accepted, amends ADR-0009 and ADR-0025
---

# The time-statistics file holds the nonlinear quantities of its window

The nonlinear quantities of a window, such as the EDQNM estimates of the transfers and the scales forced HIT only logged, were computed from the window means and then lost, so the time-statistics file could not be read without the code. The analysis of a case now writes them once, after the window statistic, into that file, each family in a top-level group named for what it holds (`edqnm/`, `scales/`, later `efficiency/`), beside `mean/` and `standard_error/`. Names below a group are the code's own names. They are formed from the window means by a plan, never averaged (ADR-0025), so they have no standard error. A group already written is kept, so an older run's file can be completed. Rejected: one `derived/` group, which names the provenance and not the content; and computing them on read, since the files must stand alone.
