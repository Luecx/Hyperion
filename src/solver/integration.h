#pragma once
#include "data/fields.h"
#include "math/real.h"

// Updates that change one particle at a time, without looking at its neighbors.
// Each one has its own file, integration_*.cu.

namespace sph {

// Velocity from the acceleration
void update_velocity(Fields& f, Real dt);

// Internal energy from the stress and the viscous heating. Has to run before
// update_density(), because it uses the stress and density of the last step.
void update_energy(Fields& f, Real dt);

// Density from the velocity gradient
void update_density(Fields& f, Real dt);

// Total stress from pressure and deviator, after all material models have run
void assemble_stress(Fields& f);

// Positions from the velocity. Sets rebuild_needed once a particle has moved so
// far that the neighbor list, built with the given skin, may miss a neighbor.
void update_positions(
    Fields& f,
    Real    dt,
    Real    skin);

// Remembers the positions the neighbor list was built with and clears
// rebuild_needed, because the list is up to date now
void store_reference_positions(Fields& f);

} // namespace sph
