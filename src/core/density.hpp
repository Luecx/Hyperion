#pragma once

#include "core/types.hpp"

namespace sph {

// Fixed-h cubic-kernel mass density. Includes coincident points, unlike the
// gradient. The caller adds the self contribution exactly once.
SPH_HD inline Real density_contribution(Vec3 delta, Real mass, Real h) {
    const Real r2 = dot(delta,delta);
    if (r2 >= Real(4)*h*h) return 0;
    return mass * kernel(::sqrt(r2),h);
}

} // namespace sph
