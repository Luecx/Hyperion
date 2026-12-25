#pragma once
#include <array>
#include <math.h>
#include <stdexcept>
#include "materials/material_point.h"
#include "math/finite.h"

namespace sph {

// Rate form of linear elasticity, dp/dt = -K tr(L).
struct LinearEos {
    static constexpr int state_size = 0;
    static constexpr std::array<const char*, state_size> state_names{}; // for the output

    SPH_HD void init(const MaterialPoint& p, State state) const;
    SPH_HD void update(const MaterialPoint& p, State state) const;

    Real bulk{};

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

SPH_HD inline void LinearEos::init(const MaterialPoint& p, State state) const {
    p.energy   = 0;
    p.pressure = 0;
    update(p, state);
}

SPH_HD inline void LinearEos::update(const MaterialPoint& p, State) const {
    linear_pressure(*this, p.velocity_grad, p.dt, p.density, p.pressure, p.sound_speed);
}

} // namespace sph
