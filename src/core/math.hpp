#pragma once

#include "core/types.hpp"
#include <cmath>

namespace sph {

// ------------------------------------------------------------
// Scalar
// ------------------------------------------------------------

// False for NaN and infinity.
SPH_HD inline bool finite(Real x) { return x <= max_real && x >= -max_real; }

// ------------------------------------------------------------
// Vector
// ------------------------------------------------------------

struct Vec3 {
    Real x{}, y{}, z{};

    SPH_HD Real  operator[](int i) const { return i == 0 ? x : i == 1 ? y : z; }
    SPH_HD Real& operator[](int i)       { return i == 0 ? x : i == 1 ? y : z; }
};

SPH_HD inline Vec3 operator+(Vec3 a, Vec3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
SPH_HD inline Vec3 operator-(Vec3 a, Vec3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
SPH_HD inline Vec3 operator*(Vec3 a, Real s) { return {a.x * s, a.y * s, a.z * s}; }
SPH_HD inline Vec3 operator/(Vec3 a, Real s) { return a * (Real(1) / s); }

SPH_HD inline Real dot(Vec3 a, Vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
SPH_HD inline bool finite(Vec3 a) { return finite(a.x) && finite(a.y) && finite(a.z); }

// ------------------------------------------------------------
// Symmetric 3x3 matrix, e.g. stress
// ------------------------------------------------------------

struct Sym3 {
    Real xx{}, yy{}, zz{}, xy{}, xz{}, yz{};

    SPH_HD Real at(int i, int j) const {
        if (i == j) return i == 0 ? xx : i == 1 ? yy : zz;
        if (i + j == 1) return xy;
        if (i + j == 2) return xz;
        return yz;
    }
};

SPH_HD inline Sym3 identity_sym() { return {1, 1, 1, 0, 0, 0}; }

SPH_HD inline bool finite(Sym3 s) {
    return finite(s.xx) && finite(s.yy) && finite(s.zz)
        && finite(s.xy) && finite(s.xz) && finite(s.yz);
}

SPH_HD inline Vec3 mul(Sym3 s, Vec3 v) {
    return {
        s.xx * v.x + s.xy * v.y + s.xz * v.z,
        s.xy * v.x + s.yy * v.y + s.yz * v.z,
        s.xz * v.x + s.yz * v.y + s.zz * v.z,
    };
}

// ------------------------------------------------------------
// General 3x3 matrix, e.g. velocity gradient
// ------------------------------------------------------------

struct Mat3 {
    Real a[3][3]{};
};

SPH_HD inline Real trace(const Mat3& m) { return m.a[0][0] + m.a[1][1] + m.a[2][2]; }

// m += scale * u v^T
SPH_HD inline void outer_add(Mat3& m, Vec3 u, Vec3 v, Real scale) {
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            m.a[i][j] += scale * u[i] * v[j];
}

// a * b
SPH_HD inline Mat3 right_multiply_sym(const Mat3& a, Sym3 b) {
    Mat3 result{};
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            for (int k = 0; k < 3; ++k)
                result.a[i][j] += a.a[i][k] * b.at(k, j);
    return result;
}

} // namespace sph
