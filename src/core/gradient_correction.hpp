#pragma once

#include "core/math.hpp"

namespace sph {

// SPH computes a gradient as a sum over neighbors. Where neighbors are missing,
// for example at a free surface, that sum is wrong even for a linear field.
// The correction measures the error with the moment matrix
//
//     M_i = sum_j  m_j / rho_i * (x_j - x_i) (x) grad W_ij
//
// which is the identity for a complete neighborhood, and multiplies the
// gradient by B_i, approximately the inverse of M_i.

// Adds one neighbor to M. d = x_i - x_j, weight = m_j / rho_i.
SPH_HD inline void add_to_moment(Sym3& M, Vec3 d, Vec3 gradW, Real weight) {
    M.xx -= weight * d.x * gradW.x;
    M.yy -= weight * d.y * gradW.y;
    M.zz -= weight * d.z * gradW.z;
    M.xy -= Real(0.5) * weight * (d.x * gradW.y + d.y * gradW.x);
    M.xz -= Real(0.5) * weight * (d.x * gradW.z + d.z * gradW.x);
    M.yz -= Real(0.5) * weight * (d.y * gradW.z + d.z * gradW.y);
}

// Solves A X = R for a symmetric positive definite A (Cholesky).
// False if A is not positive definite.
SPH_HD inline bool solve_positive_definite(const Mat3& A, const Mat3& R, Mat3& X) {
    // A = L L^T
    Mat3 L{};
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j <= i; ++j) {
            Real value = A.a[i][j];
            for (int k = 0; k < j; ++k) value -= L.a[i][k] * L.a[j][k];

            if (i == j) {
                if (!finite(value) || value <= 0) return false;
                L.a[i][j] = ::sqrt(value);
            } else {
                L.a[i][j] = value / L.a[j][j];
            }
        }

    for (int column = 0; column < 3; ++column) {
        // L y = R
        Real y[3]{};
        for (int i = 0; i < 3; ++i) {
            Real value = R.a[i][column];
            for (int k = 0; k < i; ++k) value -= L.a[i][k] * y[k];
            y[i] = value / L.a[i][i];
        }
        // L^T x = y
        for (int i = 2; i >= 0; --i) {
            Real value = y[i];
            for (int k = i + 1; k < 3; ++k) value -= L.a[k][i] * X.a[k][column];
            X.a[i][column] = value / L.a[i][i];
        }
    }
    return true;
}

// Damped inverse of the moment matrix:
//
//     B = (M^T M + lambda^2 I)^-1 M^T
//     lambda^2 = (1/64)^2 + (0.01 |M|)^2
//
// With few neighbors M is nearly singular and a plain inverse would explode.
// The damping instead lets B go to zero in directions without neighbors.
// The two constants are numerical choices, not calibrated values.
SPH_HD inline bool gradient_correction(Sym3 M, Sym3& B) {
    constexpr Real absolute_damping = Real(1.0 / 64.0);
    constexpr Real relative_damping = Real(0.01);

    B = {};
    if (!finite(M)) return false;

    // Divide by the largest entry so that M^T M cannot overflow.
    Real scale = 1;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) {
            const Real entry = M.at(i, j) < 0 ? -M.at(i, j) : M.at(i, j);
            if (entry > scale) scale = entry;
        }

    Mat3 A{};
    Real norm2 = 0;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) {
            A.a[i][j] = M.at(i, j) / scale;
            norm2 += A.a[i][j] * A.a[i][j];
        }

    const Real absolute = absolute_damping / scale;
    const Real lambda2 = absolute * absolute + relative_damping * relative_damping * norm2;

    // A^T A + lambda^2 I
    Mat3 normal{};
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j <= i; ++j) {
            Real value = i == j ? lambda2 : Real(0);
            for (int k = 0; k < 3; ++k) value += A.a[k][i] * A.a[k][j];
            normal.a[i][j] = normal.a[j][i] = value;
        }

    // A is symmetric, so A^T = A on the right-hand side.
    Mat3 X{};
    if (!solve_positive_definite(normal, A, X)) return false;

    // Undo the scaling and remove rounding asymmetry.
    B = {
        X.a[0][0] / scale,
        X.a[1][1] / scale,
        X.a[2][2] / scale,
        (X.a[0][1] + X.a[1][0]) * (Real(0.5) / scale),
        (X.a[0][2] + X.a[2][0]) * (Real(0.5) / scale),
        (X.a[1][2] + X.a[2][1]) * (Real(0.5) / scale),
    };
    return finite(B);
}

} // namespace sph
