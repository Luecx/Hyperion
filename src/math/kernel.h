#pragma once
#include <math.h>
#include "real.h"
#include "vec3.h"
#include "core/function.h"

namespace sph {

// Cubic B-spline in three dimensions for smoothing length h.
// It is zero for distances r of 2h and more.
SPH_HD inline Real kernel(Real r, Real h) {
    const Real q = r / h;
    if (q >= 2) return 0;

    const Real f = q < 1 ? 1 - Real(1.5) * q * q + Real(0.75) * q * q * q
                         : Real(0.25) * (2 - q) * (2 - q) * (2 - q);
    return f / (pi * h * h * h);
}

// Gradient of the kernel with respect to x_i, where delta = x_i - x_j.
// It is zero if both points coincide.
SPH_HD inline Vec3 kernel_grad(Vec3 delta, Real h) {
    const Real r2 = dot(delta, delta);
    if (r2 <= 0 || r2 >= 4 * h * h) return {};

    const Real r = ::sqrt(r2);
    const Real q = r / h;
    const Real f = q < 1 ? -3 * q + Real(2.25) * q * q
                         : -Real(0.75) * (2 - q) * (2 - q);
    return delta * (f / (pi * h * h * h * h * r));
}

} // namespace sph
