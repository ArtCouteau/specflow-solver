# Nonlinear quantities are formed after averaging

A window statistic averages only what is linear in the samples (raw moments, counts over fixed bins, spectra, budgets); standardized moments, densities, scales and EDQNM estimates are formed from the window means and stored in the time-statistics file, without a standard error. A time mean of an instantaneous skewness is not the skewness of the window, which the earlier pipelines got wrong.
