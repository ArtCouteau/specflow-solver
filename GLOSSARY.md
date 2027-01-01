# Specflow

Specflow simulates flows in a periodic domain with a pseudo-spectral method: variables evolve as Fourier coefficients, and nonlinear products are formed at the mesh points.

The glossary holds the code's own model only: physics and numerics terms, such as a closure, a filter or dealiasing, keep the field's usual meaning and are not defined here.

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
The variables at one instant, each identified by its name, together with that instant.
_Avoid_: solution, solution variable

**Variable**:
A named scalar or vector field of the state, evolved by exactly one equation (e.g. velocity).
_Avoid_: unknown, prognostic field

**Equation**:
The evolution law of one variable: a sum of terms, optionally followed by a projection.
_Avoid_: model, system

**Term**:
One additive piece of an equation's tendency: advection, diffusion, drag, stress closure or forcing.
_Avoid_: kind

**Form**:
One way of computing a term, such as the divergence form of advection; the forms of a term share its parameters, and each may add its own.
_Avoid_: kind, variant

**Linear term**:
A term that is linear in its equation's variable and diagonal in spectral space, fully described by one multiplier per wavenumber (e.g. diffusion or drag).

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

## Analysis

**Diagnostic**:
A quantity derived from one state for monitoring or analysis: a scalar such as kinetic energy, dissipation, enstrophy or divergence, or a function such as a spectrum, a PDF or a structure function.
_Avoid_: observable, quantity

**Statistic**:
A diagnostic accumulated over the samples of a window, such as the mean of a spectrum over a window or a PDF built from many states.
_Avoid_: diagnostic, average

**Window**:
The time interval whose samples a statistic accumulates, taken in a statistically steady state.
_Avoid_: averaging period

**Plane**:
The values of a field at the mesh points where one coordinate $x_i$ is held fixed, kept to look at a run without its full state.
_Avoid_: slice, cut

**Coordinate**:
The values along one axis of a stored diagnostic, with their name and label, such as the time of a time series or the shell wavenumbers of a spectrum.
_Avoid_: scale, dimension scale, axis values

## Runs

**Simulation**:
The time integration of a set of equations from an initial state over a time interval, together with its outputs.
_Avoid_: solver

**Case**:
A self-contained script of one flow, whose parameters but the mesh size are fixed for its validation.
_Avoid_: setup, example, configuration

**Reference**:
Published data of a flow, from another code or an experiment, such as the Incompact3d Taylor-Green vortex or Comte-Bellot and Corrsin's spectra, that a run is compared with.
_Avoid_: benchmark, ground truth

**Benchmark**:
The stored output of one of our own runs, which later runs with the same parameters must reproduce.
_Avoid_: reference, golden file, baseline

**Validation**:
A case run on a prescribed mesh and compared with a reference or a benchmark under stated acceptance criteria.
_Avoid_: verification, validation case

**Run**:
One integration of a simulation up to an end time: a fresh run from an initial state at its start time, or a resumed run from a chosen snapshot holding a restart.
_Avoid_: job

**Time-step limiter**:
A rule that caps the time step from the state, such as a CFL number or a diffusion number kept below a target. It bounds every time step of a run but the first, which is the given one or, on resuming, the one the restart proposed. The integrator takes the smallest maximum time step of its limiters; without any, the time step is fixed.
_Avoid_: time-step controller, time stepper, step-size control

**Landing tolerance**:
The relative margin within which a time step is shortened to land exactly on an output time or the end of a run, rather than leaving a sliver of a step.

**Snapshot**:
Everything a run writes at one output time: the diagnostics due at that time and, where one is due, the restart.
_Avoid_: dump, checkpoint

**Restart**:
The part of a snapshot a run can resume from: the state, the stochastic processes, the proposed time step and the step.
_Avoid_: checkpoint, dump

**Online pass**:
The computation of the diagnostics planned before a run from its live state, at the output times of each of its diagnostics.
_Avoid_: in-run diagnostics

**Time series**:
Chosen diagnostics of the snapshots, gathered after a run into one table with a row per snapshot.
_Avoid_: history, log

**Offline pass**:
A loop over the snapshots holding a restart, after the run, that computes diagnostics from it and adds them to the snapshot's diagnostics.
_Avoid_: post-processing

**Export**:
The one file of a run written for reading outside the solver: the run info and the files the case lists, each with its labels and coordinates.
_Avoid_: dump, archive

## Computation

**Expression**:
A node of a computation graph: a leaf, an operation or a composite.
_Avoid_: node, graph

**Leaf**:
An expression with no operands: an argument, a capture, geometry or a constant.
_Avoid_: input, wrapper

**Argument**:
A leaf whose value is handed in at each evaluation, identified by its name, such as a variable or the time.
_Avoid_: input, placeholder

**Capture**:
A leaf that is the live tensor of the one object that owns and writes it, such as the time step taken or a stochastic process's values.
_Avoid_: buffer, variable

**Geometry**:
A leaf that is an array of the mesh, such as the wavenumbers or the coordinates.
_Avoid_: mesh leaf, mesh array

**Operation**:
An expression that computes a tensor from its operands' tensors.
_Avoid_: primitive, kernel, operator

**Composite**:
A named expression that a plan expands into other expressions.
_Avoid_: macro, formula

**Request**:
A named expression, with its label and one coordinate per axis of its value, that a plan computes and an output stores under that name.
_Avoid_: query, output

**Plan**:
The ordered, merged expressions of a set of requests, evaluated in one pass.
_Avoid_: evaluator, schedule

**Total**:
An operation that sums any number of operands.
_Avoid_: sum, accumulator

**Component**:
One scalar field of a field, indexed from its last component axis.
_Avoid_: entry, element

**Componentwise operation**:
An operation whose every component reads only that component of its operands.
_Avoid_: pointwise operation

**Reduction**:
An operation that replaces the axes after a field's components, such as a volume average, a shell sum or a plane.
_Avoid_: contraction

## Parallelism

**Decomposition**:
The split of the mesh across ranks; the serial decomposition gives the whole mesh to rank 0.

**Rank**:
One process of a distributed simulation, holding its part of the decomposition; ranks are numbered from 0. Never the order of a tensor; "process" alone always means a rank, never a stochastic process.
_Avoid_: process, worker
