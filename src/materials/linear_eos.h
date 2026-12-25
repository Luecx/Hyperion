#pragma once

#include <math.h>
#include "materials/material.h"
#include "math/mat3.h"

namespace sph {

// Rate form of linear elasticity, dp/dt = -K tr(L).
struct LinearEos {
    static constexpr Phase phase = Phase::eos;
    static constexpr const char* name = "linear_eos";
    Real bulk{};

    Real initial_energy(Real) const { return 0; }
    void validate() const {
        if (!finite(bulk) || bulk <= 0) throw std::invalid_argument("invalid bulk modulus");
    }
};

// pressure: old value, updated in place. Both results are NaN if they are invalid.
SPH_HD inline void linear_pressure(const LinearEos& eos, Mat3 L, Real dt, Real rho,
    Real& pressure, Real& sound_speed) {
    const Real p = pressure - dt*eos.bulk*trace(L);
    pressure = sound_speed = nan_real;
    // Infinity must not leave this function: the spall cutoff would set it to zero.
    if (!finite(rho) || rho <= 0 || !finite(p)) return;
    pressure = p;
    sound_speed = ::sqrt(eos.bulk/rho);
}

} // namespace sph
