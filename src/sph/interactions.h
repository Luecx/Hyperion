#pragma once
#include "data/fields.h"
#include "grid/neighbor_list.h"
#include "math/real.h"

// Steps that sum over the neighbors of each particle. The forces are in forces.h.

namespace sph {

// Correction of the kernel gradient. It is the identity if enabled is false and
// NaN if it cannot be computed.
void compute_correction(Fields& f, const NeighborList& neighbors, Real h, bool enabled);

// Stress of each particle as used by compute_forces()
void compute_weighted_stress(Fields& f);

// Corrected velocity gradient
void compute_kinematics(Fields& f, const NeighborList& neighbors, Real h);

} // namespace sph
