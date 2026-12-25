#pragma once

#include "core/math.hpp"

namespace sph {

// Cubic B-spline W(r, h) in three dimensions. It is zero for r >= 2h.
// "Smoothing kernel" is the SPH weight function, not a GPU kernel.
//
//     W(q) = 1 / (pi h^3) * { 1 - 3/2 q^2 + 3/4 q^3    0 <= q < 1
//                           { 1/4 (2 - q)^3            1 <= q < 2        q = r / h
SPH_HD inline Real smoothing_kernel(Real r, Real h) {
    const Real q = r / h;
    if (q >= 2) return 0;

    const Real w = q < 1 ? 1 - Real(1.5) * q * q + Real(0.75) * q * q * q
                         : Real(0.25) * (2 - q) * (2 - q) * (2 - q);
    return w / (pi * h * h * h);
}

// Gradient of W with respect to x_i, where d = x_i - x_j.
SPH_HD inline Vec3 smoothing_kernel_gradient(Vec3 d, Real h) {
    const Real r2 = dot(d, d);
    if (r2 <= 0 || r2 >= 4 * h * h) return {};

    const Real r = ::sqrt(r2);
    const Real q = r / h;
    const Real dw_dq = q < 1 ? -3 * q + Real(2.25) * q * q
                             : -Real(0.75) * (2 - q) * (2 - q);
    return d * (dw_dq / (pi * h * h * h * h * r));
}

} // namespace sph
