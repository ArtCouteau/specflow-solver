---
Status: accepted, amends ADR-0009, amended by ADR-0036
---

# A request's axes are attributes of its dataset

The bin edges of a histogram, the axis and index of a plane, the band edges of a transfer and the sampled wavenumbers of the maps lived in the case script, or were written again on every row, so a file could not be read without the code. A request of a time series is now an expression or a `Labelled` request, which pairs an expression with expressions that label its dataset. The labels are evaluated once, when the outputs are opened, by their own plan, which reads geometry, constants and captures only, and are written as attributes of the dataset when it is created; the window statistic copies them onto `mean/<name>` and `standard_error/<name>`. A factory beside each expression (`histogram`, `plane`, `shell_to_shell_transfer` and the four mode maps) builds the labelled request from the expression's own arguments, so a label cannot disagree with its data. Rejected: a capability base class, which is multiple inheritance; a labels map on the time series, which makes a case write each parameter twice; and coordinate datasets paired with their data by name, which is name routing.
