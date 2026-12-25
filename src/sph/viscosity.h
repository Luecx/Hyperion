#pragma once
#include "core/function.h"
#include "math/real.h"
#include "math/vec3.h"

namespace sph {

// Coefficients of the Monaghan artificial viscosity. It is switched off if
// both are zero.
struct Viscosity {
    Real alpha = 1;  // linear term, damps oscillations behind a shock
    Real beta  = 2;  // quadratic term, keeps particles apart in strong shocks

    SPH_HD bool enabled() const { return alpha > 0 || beta > 0; }

    // Viscous term of one particle pair. It is zero unless the particles approach
    // each other. d = x_i - x_j and dv = v_i - v_j, while density and sound_speed
    // are averages of both particles.
    SPH_HD Real pair(
        const Vec3 d,
        const Vec3 dv,
        const Real density,
        const Real sound_speed,
        const Real h) const {

        const Real approach = dot(dv, d);
        if (approach >= 0) return 0;

        // The small term in the denominator avoids a division by zero
        const Real mu = h * approach / (dot(d, d) + Real(0.01) * h * h);
        return (-alpha * sound_speed * mu + beta * mu * mu) / density;
    }
};

} // namespace sph
