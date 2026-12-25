#pragma once

#include "core/math.hpp"

namespace sph {

// Acceleration of particle i caused by stress:
//
//     a_i = sum_j  m_j * (S_i + S_j) * grad W_ij,     S = sigma * B / rho^2
//
// B is the gradient correction. S is generally not symmetric.

SPH_HD inline Mat3 weighted_stress(Sym3 stress, Sym3 correction, Real density) {
    const Real inverse = Real(1) / density;
    const Real scale = inverse * inverse;

    Mat3 S{};
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            for (int k = 0; k < 3; ++k)
                S.a[i][j] += scale * stress.at(i, k) * correction.at(k, j);
    return S;
}

// Contribution of one neighbor, still to be multiplied by its mass m_j.
SPH_HD inline Vec3 stress_acceleration(const Mat3& Si, const Mat3& Sj, Vec3 gradW) {
    Vec3 a{};
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            a[i] += (Si.a[i][j] + Sj.a[i][j]) * gradW[j];
    return a;
}

// Work rate of the stress per volume, sigma : L. Heats the material.
SPH_HD inline Real stress_power(Sym3 stress, const Mat3& velocity_grad) {
    Real power = 0;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            power += stress.at(i, j) * velocity_grad.a[i][j];
    return power;
}

} // namespace sph
