#pragma once

#include "core/smoothing_kernel.hpp"

namespace sph {

// Fixed-h cubic-kernel mass density. Includes coincident points, unlike the
// gradient. The caller adds the self contribution exactly once.
SPH_HD inline Real density_contribution(Vec3 delta, Real mass, Real h) {
    const Real r2 = dot(delta,delta);
    if (r2 >= Real(4)*h*h) return 0;
    return mass * smoothing_kernel(::sqrt(r2),h);
}

// Candidate position-functional density: fixed, reference-time calibration.
// Preconditions: positive reference density and positive initial mass sum.
// This is tested independently; not used by the production solver.
SPH_HD inline Real reference_density_sum(Real reference_density, Real initial_sum, Real current_sum) {
    return reference_density * (current_sum/initial_sum);
}

// Exact density evolution for a frozen velocity gradient over a time step.
// Preserves positivity in exact arithmetic; representability is still checked
// by the material update (no flooring/clamping of density).
SPH_HD inline Real integrate_density(Real rho, const Mat3& L, Real dt) {
    return rho*::exp(-dt*trace(L));
}

} // namespace sph
