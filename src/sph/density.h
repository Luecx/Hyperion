#pragma once
#include <math.h>
#include "core/function.h"
#include "math/kernel.h"
#include "math/mat3.h"
#include "math/real.h"
#include "math/vec3.h"

namespace sph {

// Contribution of one neighbor to the density sum, where delta = x_i - x_j.
// Unlike the kernel gradient it does not vanish if both points coincide. The
// caller has to add the particle itself once.
SPH_HD inline Real density_contribution(Vec3 delta, Real mass, Real h) {
    const Real r2 = dot(delta, delta);
    if (r2 >= Real(4) * h * h) return 0;
    return mass * kernel(::sqrt(r2), h);
}

// Density from the change of the density sum since the start. Both the reference
// density and the initial sum must be positive. Only used in tests so far.
SPH_HD inline Real reference_density_sum(Real reference_density, Real initial_sum, Real current_sum) {
    return reference_density * (current_sum / initial_sum);
}

// Density after a time step with constant velocity gradient L. The exponential
// is the exact solution and keeps the density positive.
SPH_HD inline Real integrate_density(Real rho, Mat3 L, Real dt) {
    return rho * ::exp(-dt * trace(L));
}

} // namespace sph
