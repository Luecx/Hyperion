#pragma once
#include "real.h"
#include "vec3.h"
#include "core/function.h"

namespace sph {

// General 3x3 matrix. All nine entries are stored row by row.
struct Mat3 {
    Real data[9];

    // Access by row and column
    SPH_HD Real  operator()(int i, int j) const { return data[3 * i + j]; }
    SPH_HD Real& operator()(int i, int j)       { return data[3 * i + j]; }

    // Copy of a single row or column
    SPH_HD Vec3 row(int i) const { return {data[3 * i], data[3 * i + 1], data[3 * i + 2]}; }
    SPH_HD Vec3 col(int j) const { return {data[j],     data[3 + j],     data[6 + j]}; }

    // Sign: unary plus returns a copy, unary minus negates every entry
    SPH_HD friend Mat3 operator+(Mat3 a) { return a; }
    SPH_HD friend Mat3 operator-(Mat3 a) { for (int i = 0; i < 9; ++i) a.data[i] = -a.data[i]; return a; }

    // Addition, entry by entry
    SPH_HD friend Mat3& operator+=(Mat3& a, Mat3 b) { for (int i = 0; i < 9; ++i) a.data[i] += b.data[i]; return a; }
    SPH_HD friend Mat3  operator+ (Mat3  a, Mat3 b) { return a += b; }

    // Subtraction, entry by entry
    SPH_HD friend Mat3& operator-=(Mat3& a, Mat3 b) { for (int i = 0; i < 9; ++i) a.data[i] -= b.data[i]; return a; }
    SPH_HD friend Mat3  operator- (Mat3  a, Mat3 b) { return a -= b; }

    // Multiplication by a scalar, entry by entry
    SPH_HD friend Mat3& operator*=(Mat3& a, Real b) { for (int i = 0; i < 9; ++i) a.data[i] *= b; return a; }
    SPH_HD friend Mat3  operator* (Mat3  a, Real b) { return a *= b; }
    SPH_HD friend Mat3  operator* (Real  a, Mat3 b) { return b *= a; }

    // Division by a scalar, computed as multiplication by 1 / b
    SPH_HD friend Mat3& operator/=(Mat3& a, Real b) { return a *= Real(1) / b; }
    SPH_HD friend Mat3  operator/ (Mat3  a, Real b) { return a /= b; }

    // Matrix-vector product
    SPH_HD friend Vec3 operator*(Mat3 a, Vec3 b) {
        return {dot(a.row(0), b), dot(a.row(1), b), dot(a.row(2), b)};
    }

    // Matrix product (not entry by entry): c(i, j) = row i of a times column j of b
    SPH_HD friend Mat3 operator*(Mat3 a, Mat3 b) {
        Mat3 c;
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j)
                c(i, j) = dot(a.row(i), b.col(j));
        return c;
    }

    // Trace: sum of the diagonal entries
    SPH_HD friend Real trace(Mat3 a) { return a(0, 0) + a(1, 1) + a(2, 2); }

    // Transpose: swaps rows and columns
    SPH_HD friend Mat3 transpose(Mat3 a) {
        return {a(0, 0), a(1, 0), a(2, 0),
                a(0, 1), a(1, 1), a(2, 1),
                a(0, 2), a(1, 2), a(2, 2)};
    }
};

// Outer product of two vectors: c(i, j) = a[i] * b[j]
SPH_HD inline Mat3 outer(Vec3 a, Vec3 b) {
    return {a.x() * b.x(), a.x() * b.y(), a.x() * b.z(),
            a.y() * b.x(), a.y() * b.y(), a.y() * b.z(),
            a.z() * b.x(), a.z() * b.y(), a.z() * b.z()};
}

} // namespace sph