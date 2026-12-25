
#pragma once
#include "real.h"
#include "core/function.h"

namespace sph {

struct Vec3 {
    Real data[3];

    inline SPH_HD Real x() const { return data[0]; }
    inline SPH_HD Real y() const { return data[1]; }
    inline SPH_HD Real z() const { return data[2]; }

    inline SPH_HD Real& x() { return data[0]; }
    inline SPH_HD Real& y() { return data[1]; }
    inline SPH_HD Real& z() { return data[2]; }

    inline SPH_HD Real  operator[](int i) const { return data[i]; }
    inline SPH_HD Real& operator[](int i)       { return data[i]; }

    // Sign
    SPH_HD friend Vec3  operator+ (Vec3  a)         { return a; }
    SPH_HD friend Vec3  operator- (Vec3  a)         { return {-a.x(), -a.y(), -a.z()}; }

    // Addition
    SPH_HD friend Vec3& operator+=(Vec3& a, Vec3 b) { a.x() += b.x(); a.y() += b.y(); a.z() += b.z(); return a; }
    SPH_HD friend Vec3  operator+ (Vec3  a, Vec3 b) { return a += b; }

    // Subtraction
    SPH_HD friend Vec3& operator-=(Vec3& a, Vec3 b) { a.x() -= b.x(); a.y() -= b.y(); a.z() -= b.z(); return a; }
    SPH_HD friend Vec3  operator- (Vec3  a, Vec3 b) { return a -= b; }

    // Multiplication (Vec3 * Vec3 is component-wise)
    SPH_HD friend Vec3& operator*=(Vec3& a, Vec3 b) { a.x() *= b.x(); a.y() *= b.y(); a.z() *= b.z(); return a; }
    SPH_HD friend Vec3& operator*=(Vec3& a, Real b) { a.x() *= b;     a.y() *= b;     a.z() *= b;     return a; }
    SPH_HD friend Vec3  operator* (Vec3  a, Vec3 b) { return a *= b; }
    SPH_HD friend Vec3  operator* (Vec3  a, Real b) { return a *= b; }
    SPH_HD friend Vec3  operator* (Real  a, Vec3 b) { return b *= a; }

    // Division (Vec3 / Vec3 is component-wise)
    SPH_HD friend Vec3& operator/=(Vec3& a, Vec3 b) { a.x() /= b.x(); a.y() /= b.y(); a.z() /= b.z(); return a; }
    SPH_HD friend Vec3& operator/=(Vec3& a, Real b) { return a *= Real(1) / b; }
    SPH_HD friend Vec3  operator/ (Vec3  a, Vec3 b) { return a /= b; }
    SPH_HD friend Vec3  operator/ (Vec3  a, Real b) { return a /= b; }
    SPH_HD friend Vec3  operator/ (Real  a, Vec3 b) { return {a / b.x(), a / b.y(), a / b.z()}; }

    // Dot product
    SPH_HD friend Real  dot       (Vec3  a, Vec3 b) { return a.x() * b.x() + a.y() * b.y() + a.z() * b.z(); }
};
}
