#pragma once
#include <math.h>
#include "core/function.h"
#include "math/mat3.h"
#include "math/real.h"
#include "math/sym3.h"

namespace sph {

// Deviatoric part of a stress: the mean value of the diagonal is removed
SPH_HD inline Sym3 deviator(Sym3 s) {
    const Real mean = trace(s) / Real(3);
    s.xx() -= mean;
    s.yy() -= mean;
    s.zz() -= mean;
    return s;
}

// Von Mises equivalent stress, sqrt(3/2 s : s) with the deviator s
SPH_HD inline Real von_mises(Sym3 s) {
    s = deviator(s);
    return ::sqrt(Real(1.5) * (s.xx() * s.xx() + s.yy() * s.yy() + s.zz() * s.zz()
        + Real(2) * (s.xy() * s.xy() + s.xz() * s.xz() + s.yz() * s.yz())));
}

// Total stress from the deviator and a pressure that is positive in compression
SPH_HD inline Sym3 total_stress(Real pressure, Sym3 s) {
    s.xx() -= pressure;
    s.yy() -= pressure;
    s.zz() -= pressure;
    return s;
}

// Deviatoric stress after an elastic step with velocity gradient L and shear
// modulus G. The Jaumann rate makes sure that a pure rotation only rotates the
// stress. The pressure is not included, it comes from the equation of state.
SPH_HD inline Sym3 deviatoric_trial(Sym3 old, Mat3 L, Real G, Real dt) {
    old = deviator(old);

    // Rate of rotation: the antisymmetric part of L
    const Mat3 W = Real(0.5) * (L - transpose(L));

    Mat3 next{};
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) {
            Real rate = G * (L(i, j) + L(j, i));
            for (int k = 0; k < 3; ++k) rate += W(i, k) * old(k, j) - old(i, k) * W(k, j);
            next(i, j) = old(i, j) + dt * rate;
        }

    // next is symmetric up to rounding errors, which the mean removes
    return deviator({next(0, 0), next(1, 1), next(2, 2),
                     (next(0, 1) + next(1, 0)) * Real(0.5),
                     (next(0, 2) + next(2, 0)) * Real(0.5),
                     (next(1, 2) + next(2, 1)) * Real(0.5)});
}

} // namespace sph
