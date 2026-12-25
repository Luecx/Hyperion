#pragma once
#include "real.h"
#include "vec3.h"
#include "mat3.h"
#include "core/function.h"

namespace sph {

// Symmetric 3x3 matrix. Only the six independent entries are stored,
// in the order xx, yy, zz, xy, xz, yz.
struct Sym3 {
    Real data[6];

    // Read access by name
    SPH_HD Real xx() const { return data[0]; }
    SPH_HD Real yy() const { return data[1]; }
    SPH_HD Real zz() const { return data[2]; }
    SPH_HD Real xy() const { return data[3]; }
    SPH_HD Real xz() const { return data[4]; }
    SPH_HD Real yz() const { return data[5]; }

    // Write access by name
    SPH_HD Real& xx() { return data[0]; }
    SPH_HD Real& yy() { return data[1]; }
    SPH_HD Real& zz() { return data[2]; }
    SPH_HD Real& xy() { return data[3]; }
    SPH_HD Real& xz() { return data[4]; }
    SPH_HD Real& yz() { return data[5]; }

    // Access by row and column. (i, j) and (j, i) refer to the same entry:
    // the diagonal maps to 0..2, and (0,1) -> 3, (0,2) -> 4, (1,2) -> 5.
    SPH_HD Real  operator()(int i, int j) const { return data[i == j ? i : i + j + 2]; }
    SPH_HD Real& operator()(int i, int j)       { return data[i == j ? i : i + j + 2]; }

    // Identity matrix: ones on the diagonal, zeros elsewhere
    SPH_HD static Sym3 identity() { return {1, 1, 1, 0, 0, 0}; }

    // Sign: unary plus returns a copy, unary minus negates every entry
    SPH_HD friend Sym3 operator+(Sym3 a) { return a; }
    SPH_HD friend Sym3 operator-(Sym3 a) { for (int i = 0; i < 6; ++i) a.data[i] = -a.data[i]; return a; }

    // Addition, entry by entry
    SPH_HD friend Sym3& operator+=(Sym3& a, Sym3 b) { for (int i = 0; i < 6; ++i) a.data[i] += b.data[i]; return a; }
    SPH_HD friend Sym3  operator+ (Sym3  a, Sym3 b) { return a += b; }

    // Subtraction, entry by entry
    SPH_HD friend Sym3& operator-=(Sym3& a, Sym3 b) { for (int i = 0; i < 6; ++i) a.data[i] -= b.data[i]; return a; }
    SPH_HD friend Sym3  operator- (Sym3  a, Sym3 b) { return a -= b; }

    // Multiplication by a scalar, entry by entry
    SPH_HD friend Sym3& operator*=(Sym3& a, Real b) { for (int i = 0; i < 6; ++i) a.data[i] *= b; return a; }
    SPH_HD friend Sym3  operator* (Sym3  a, Real b) { return a *= b; }
    SPH_HD friend Sym3  operator* (Real  a, Sym3 b) { return b *= a; }

    // Division by a scalar, computed as multiplication by 1 / b
    SPH_HD friend Sym3& operator/=(Sym3& a, Real b) { return a *= Real(1) / b; }
    SPH_HD friend Sym3  operator/ (Sym3  a, Real b) { return a /= b; }

    // Matrix-vector product
    SPH_HD friend Vec3 operator*(Sym3 a, Vec3 b) {
        return {a.xx() * b.x() + a.xy() * b.y() + a.xz() * b.z(),
                a.xy() * b.x() + a.yy() * b.y() + a.yz() * b.z(),
                a.xz() * b.x() + a.yz() * b.y() + a.zz() * b.z()};
    }

    // Matrix product. The result is generally not symmetric, hence Mat3.
    SPH_HD friend Mat3 operator*(Mat3 a, Sym3 b) { return a * to_mat3(b); }

    // Trace: sum of the diagonal entries
    SPH_HD friend Real trace(Sym3 a) { return a.xx() + a.yy() + a.zz(); }

    // Conversion to a full matrix with all nine entries
    SPH_HD friend Mat3 to_mat3(Sym3 a) {
        return {a.xx(), a.xy(), a.xz(),
                a.xy(), a.yy(), a.yz(),
                a.xz(), a.yz(), a.zz()};
    }

    // Double dot product a : b, the sum of a(i, j) * b(i, j) over all i and j
    SPH_HD friend Real ddot(Sym3 a, Mat3 b) {
        const Mat3 full = to_mat3(a);
        Real sum = 0;
        for (int i = 0; i < 3; ++i) sum += dot(full.row(i), b.row(i));
        return sum;
    }
};

} // namespace sph