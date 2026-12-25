#pragma once
#include <math.h>
#include "core/function.h"
#include "math/finite.h"
#include "math/mat3.h"
#include "math/real.h"
#include "math/sym3.h"
#include "math/vec3.h"

// Correction of the kernel gradient. Near surfaces and in irregular particle
// arrangements the plain SPH gradient is wrong even for a linear field. The
// moment matrix M measures this error, and multiplying the gradient by the
// inverse of M removes it.

namespace sph {

// Adds one neighbor to the moment matrix, the sum of w * (x_j - x_i) times the
// kernel gradient g. Here d = x_i - x_j, hence the minus signs. The weight w
// must be the one used for the velocity gradient, m_j / rho_i.
SPH_HD inline void add_moment(Sym3& m, Vec3 d, Vec3 g, Real w) {
    m.xx() -= w * d.x() * g.x();
    m.yy() -= w * d.y() * g.y();
    m.zz() -= w * d.z() * g.z();
    m.xy() -= Real(0.5) * w * (d.x() * g.y() + d.y() * g.x());
    m.xz() -= Real(0.5) * w * (d.x() * g.z() + d.z() * g.x());
    m.yz() -= Real(0.5) * w * (d.y() * g.z() + d.z() * g.y());
}

// Plain inverse of the moment matrix. Returns false and the identity if the
// matrix is nearly singular or the inverse gets too large. The solver uses
// regularized_moment() instead, this version is only kept for comparisons.
SPH_HD inline bool invert_moment(Sym3 m, Sym3& inverse) {
    inverse = Sym3::identity();
    if (!finite(m)) return false;

    // Scale by the largest diagonal entry
    Real scale = m.xx();
    if (m.yy() > scale) scale = m.yy();
    if (m.zz() > scale) scale = m.zz();
    if (scale <= Real(1e-8)) return false;

    const Real a = m.xx() / scale, b = m.yy() / scale, c = m.zz() / scale;
    const Real d = m.xy() / scale, e = m.xz() / scale, f = m.yz() / scale;

    // Cofactors, in the same order as the entries of Sym3
    const Real aa = b * c - f * f, bb = a * c - e * e, cc = a * b - d * d;
    const Real dd = e * f - c * d, ee = d * f - b * e, ff = d * e - a * f;

    const Real determinant = a * aa + d * dd + e * ee;
    if (!finite(determinant) || a <= 0 || cc <= 0 || determinant <= Real(1e-6)) return false;

    const Real factor = Real(1) / (determinant * scale);
    const Sym3 candidate = {aa * factor, bb * factor, cc * factor, dd * factor, ee * factor, ff * factor};
    if (!finite(candidate)) return false;

    // Reject large corrections, measured by the largest absolute row sum
    for (int i = 0; i < 3; ++i) {
        Real row = 0;
        for (int j = 0; j < 3; ++j) row += candidate(i, j) < 0 ? -candidate(i, j) : candidate(i, j);
        if (row > Real(32)) return false;
    }

    inverse = candidate;
    return true;
}

// Damped inverse of the moment matrix: (M^T M + lambda^2 I)^-1 M^T.
// It is close to the plain inverse for a well supported particle. Directions
// without enough neighbors go smoothly to zero instead of growing without limit.
// All entries are NaN if m is not finite or the equations cannot be solved.
SPH_HD inline Sym3 regularized_moment(Sym3 m) {
    const Sym3 invalid = Sym3::identity() * nan_real;
    if (!finite(m)) return invalid;

    // The absolute part limits the size of the correction,
    // the relative part limits the condition number
    constexpr Real absolute = Real(1.0 / 64.0);
    constexpr Real relative = Real(0.01);

    // Scale large matrices to avoid overflow. This does not change the result.
    Real scale = 1;
    for (int i = 0; i < 6; ++i) {
        const Real size = m.data[i] < 0 ? -m.data[i] : m.data[i];
        if (size > scale) scale = size;
    }

    Mat3 a = to_mat3(m);
    Real norm2 = 0;
    for (int i = 0; i < 9; ++i) {
        a.data[i] /= scale;
        norm2 += a.data[i] * a.data[i];
    }
    const Real absolute_scaled = absolute / scale;
    const Real lambda2 = absolute_scaled * absolute_scaled + relative * relative * norm2;

    // Left side of the equations: a^T a + lambda^2 I
    Mat3 normal{};
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j <= i; ++j) {
            Real value = i == j ? lambda2 : Real(0);
            for (int k = 0; k < 3; ++k) value += a(k, i) * a(k, j);
            normal(i, j) = normal(j, i) = value;
        }

    // Cholesky decomposition: normal = lower * lower^T
    Mat3 lower{};
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j <= i; ++j) {
            Real value = normal(i, j);
            for (int k = 0; k < j; ++k) value -= lower(i, k) * lower(j, k);
            if (i == j) {
                if (!finite(value) || value <= 0) return invalid;
                lower(i, j) = ::sqrt(value);
            } else {
                lower(i, j) = value / lower(j, j);
            }
        }

    // Solve for each column of a, first with lower and then with lower^T
    Mat3 result{};
    for (int j = 0; j < 3; ++j) {
        Vec3 y{};
        for (int i = 0; i < 3; ++i) {
            Real value = a(i, j);
            for (int k = 0; k < i; ++k) value -= lower(i, k) * y[k];
            y[i] = value / lower(i, i);
        }
        for (int i = 2; i >= 0; --i) {
            Real value = y[i];
            for (int k = i + 1; k < 3; ++k) value -= lower(k, i) * result(k, j);
            result(i, j) = value / lower(i, i);
        }
    }

    // Undo the scaling. The off-diagonal entries only differ by rounding errors.
    const Real half = Real(0.5) / scale;
    const Sym3 inverse = {result(0, 0) / scale,
                          result(1, 1) / scale,
                          result(2, 2) / scale,
                          (result(0, 1) + result(1, 0)) * half,
                          (result(0, 2) + result(2, 0)) * half,
                          (result(1, 2) + result(2, 1)) * half};
    return finite(inverse) ? inverse : invalid;
}

// Corrected stress of a particle divided by rho^2, as used in the momentum
// equation. The product of two symmetric matrices is generally not symmetric.
SPH_HD inline Mat3 weighted_stress(Sym3 stress, Sym3 correction, Real rho) {
    const Real inverse_rho = Real(1) / rho;
    return to_mat3(stress * (inverse_rho * inverse_rho)) * correction;
}

} // namespace sph
