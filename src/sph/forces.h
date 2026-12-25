#pragma once
#include "data/fields.h"
#include "grid/neighbor_list.h"
#include "sph/viscosity.h"

namespace sph {

// Computes the acceleration of each particle from the forces of all its
// neighbors, and the heat produced by viscosity. Needs the weighted stress.
void compute_forces(
          Fields&       f,
    const NeighborList& neighbors,
    const Viscosity&    viscosity,
          Real          h);

} // namespace sph
