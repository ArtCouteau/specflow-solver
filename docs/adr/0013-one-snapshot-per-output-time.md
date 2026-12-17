# Each output time writes its own snapshot

Every output time writes a snapshot holding the diagnostics due then, with their axes as attributes, and a restart only where one is due; time series are gathered from the snapshots after the run, and `run_info.h5` records the commit and parameters of the run and its resumes. Nothing is buffered, so a crash loses nothing written, a blow-up shows at once, and every file reads without the case script. Rejected: rows buffered until a snapshot, and series files appended online, which put their whole history at risk when a run dies mid-write.
