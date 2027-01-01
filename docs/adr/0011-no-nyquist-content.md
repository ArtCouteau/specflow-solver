# Spectral fields carry no Nyquist content

Every spectral field is zero on the Nyquist modes: the forward transform and the initial state mask them, so derivatives and $1/\kappa^2$ use the wavenumbers themselves. Rejected: separate derivative wavenumbers zero on the Nyquist modes, two sets easy to confuse; and odd $N$, which breaks the even meshes and benchmarks.
