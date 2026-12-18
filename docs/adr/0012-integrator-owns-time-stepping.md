# The integrator owns its time stepping

The integrator proposes each time step from its limiters, stateless rules each giving a rate from the state, the smallest of their maxima winning; the simulation only shortens a step to land exactly on each output time, and a shortened step never becomes the next proposal, so outputs do not disturb an adaptive time step. The time step taken and the proposed time step are two separate captures, never one name. Rejected: a time-step controller beside the integrator, which could not combine several limits.
