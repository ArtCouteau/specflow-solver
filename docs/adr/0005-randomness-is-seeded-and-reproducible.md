# Every random draw is seeded and reproducible

Every random source, an initial field or a stochastic process, draws from its own seeded CPU generator; the seeds are recorded with the run, and a stochastic process is saved in every restart. A run is then the same bit for bit on CPU and GPU and on every rank, and a resumed run reproduces the uninterrupted one.
