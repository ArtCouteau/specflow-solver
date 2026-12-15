---
Status: accepted
---

# Convolution partners go through the decomposition

The transfer between modes $T(\kappa|\kappa')$ needs, at each $\kappa'$, the coefficient at $\kappa - \kappa'$: a reflection and a shift of the whole spectral domain, which on a distributed mesh crosses ranks. Under ADR-0006 physics code never touches the layout, so the decomposition gains a method, `convolution_partner`, that returns $f(n - n')$ at each local $n'$ of the half-spectrum layout for an integer wavevector $n$: it reads the conjugate when $n - n'$ lies in the other half and gives zero when it falls outside the mesh, with no periodic wrap. The other half of a map needs no second method, since $f(n + n'') = \overline{f(-n - n'')}$ is the conjugate of the partner for $-n$. Physics never reflects or shifts spectral fields; the serial decomposition implements the method by indexing, and a distributed decomposition will implement it by exchanging slabs. The same method serves every field, the velocity and the modal energy alike. Rejected: building the partner in physics code from a gathered full field, which breaks ADR-0006 and holds the whole domain on one rank.
