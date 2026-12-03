# Specflow

Specflow simulates flows in a periodic domain with a pseudo-spectral method: variables evolve as Fourier coefficients, and nonlinear products are formed at the mesh points.

## Domain

**Periodic domain**:
The cube of side $L$ in $d = 1$, 2 or 3 dimensions, periodic in every direction.
_Avoid_: triply periodic domain, box

**Mesh**:
The discretization of the periodic domain: $N$ equispaced points per direction, $N$ even, and the matching wavenumbers.
_Avoid_: grid

## Representation

**Physical space**:
The representation of a field by its values at the mesh points.
_Avoid_: real space, grid space

**Spectral space**:
The representation of a field by its Fourier coefficients on the mesh wavenumbers. Variables are always held in spectral space.
_Avoid_: Fourier space, wavenumber space

## Evolution

**State**:
The variables at one instant, each identified by its name.
_Avoid_: solution, solution variable

**Variable**:
A named field of the state, evolved by exactly one equation (e.g. velocity).
_Avoid_: unknown, prognostic field

**Equation**:
The evolution law of one variable: a sum of terms, optionally followed by a projection.
_Avoid_: model, system

**Term**:
One additive piece of an equation's tendency: advection, diffusion, stress closure or forcing.

**Linear term**:
A term that is linear in its equation's variable and diagonal in spectral space, fully described by one multiplier per wavenumber (e.g. diffusion).

**Nonlinear term**:
Any term that is not a linear term, evaluated from the state (advection, stress closures, forcing). Forcing is one, although it does not depend on the state.
_Avoid_: explicit term

**Stochastic process**:
Random values that evolve in time independently of the flow, advanced once after each step and read by a term, such as the Ornstein–Uhlenbeck process behind forcing. It is separate from the state and from the terms that read it, and it carries its own random generator.
_Avoid_: process (alone), term state, history, auxiliary state

**Tendency**:
The time derivative of a variable, as a function of the state and the time.
_Avoid_: RHS, right-hand side

**Linear operator**:
The part of an equation's tendency formed by its linear terms: one multiplier per wavenumber.
_Avoid_: stiff part, implicit part

**Contribution**:
The part of an equation's tendency produced by one term, with the equation's projection applied.

**Projection**:
The removal of the gradient part of a vector field; it enforces incompressibility in place of a pressure term.
_Avoid_: pressure term, pressure solve

## Terms

**Advection**:
Transport of a variable by the velocity, the velocity included. The only dealiased term.
_Avoid_: convection

**Diffusion**:
The linear term of molecular diffusion of a variable, with a constant diffusivity (the viscosity, for the velocity).
_Avoid_: viscous term, dissipation

**Stress closure**:
A term whose stress tensor is modeled from the local velocity gradient in physical space, such as Smagorinsky or a generalized Newtonian viscosity. The only Fourier-smoothed term.
_Avoid_: LES term, viscosity model

**Forcing**:
A term that injects energy at prescribed wavenumbers, independently of the flow, such as Ornstein–Uhlenbeck forcing.

## Aliasing

**Dealiasing**:
The exact removal of aliasing errors from a quadratic product.
_Avoid_: filtering, smoothing

**Fourier smoothing**:
A smooth damping of the highest wavenumbers, used where a product is not quadratic and cannot be dealiased exactly.
_Avoid_: dealiasing, spectral filter

## Analysis

**Diagnostic**:
A quantity derived from one state for monitoring or analysis: a scalar such as kinetic energy, dissipation, enstrophy or divergence, or a function such as a spectrum, a PDF or a structure function.
_Avoid_: observable, quantity

**Average**:
The mean of a field over the periodic domain, computed as a Parseval sum over the wavenumbers and written $\langle \cdot \rangle$.
_Avoid_: spatial mean, volume average, mean

**Fluctuation**:
A field minus its average.
_Avoid_: perturbation, fluctuating part

**Statistic**:
A diagnostic accumulated over the samples of a window, such as the window mean of a spectrum or a PDF built from many states.
_Avoid_: diagnostic, average

**Window**:
The time interval whose samples a statistic accumulates, taken in a statistically steady state.
_Avoid_: averaging period

**Window mean**:
The mean of a diagnostic over the samples of a window.
_Avoid_: time average, average

**Dissipation**:
The rate at which kinetic energy is lost to viscosity. A diagnostic, not a term.
_Avoid_: diffusion

**Injection rate**:
The rate at which forcing adds kinetic energy. A diagnostic, not a term.
_Avoid_: power input, energy input

**Budget**:
The split of the rate of change of a quadratic quantity, such as kinetic energy, into the contributions of each term.
_Avoid_: balance

**Budget spectrum**:
One term's contribution to the rate of change of the energy spectrum, shell by shell.
_Avoid_: transfer spectrum, energy transfer

**Flux**:
The rate at which advection carries energy out of the ball of shells below a wavenumber.
_Avoid_: cumulative transfer

## Runs

**Simulation**:
The time integration of a set of equations from an initial state over a time interval, together with its outputs.
_Avoid_: solver

**Run**:
One integration of a simulation up to an end time: a fresh run from an initial state at time 0, or a resumed run from the latest snapshot.
_Avoid_: restart, job

**Time-step controller**:
The rule that proposes each time step from the state: a fixed time step, or one set by a CFL number.
_Avoid_: time stepper, step-size control

**Landing tolerance**:
The relative margin within which a time step is shortened to land exactly on an output time or the end of a run, rather than leaving a sliver of a step.

**Snapshot**:
The state and the stochastic processes saved by a run at one output time, to which the offline pass adds diagnostics; a resumed run starts from the state of the latest one.
_Avoid_: dump, checkpoint, restart file

**Offline pass**:
A loop over a run's snapshots, after the run, that computes diagnostics from each snapshot and adds them to it.
_Avoid_: post-processing, in-run diagnostics

## Parallelism

**Decomposition**:
The split of the mesh across ranks; the serial decomposition gives the whole mesh to rank 0.

**Rank**:
One process of a distributed simulation, holding its part of the decomposition; ranks are numbered from 0. Never the order of a tensor; "process" alone always means a rank, never a stochastic process.
_Avoid_: process, worker
