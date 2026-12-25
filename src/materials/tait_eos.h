#pragma once
#include <array>
#include <math.h>
#include <stdexcept>
#include "materials/material_point.h"
#include "math/finite.h"

namespace sph {

// Tait equation of state for weakly compressible fluids such as water. The
// pressure depends on the density only, so the energy has no influence on it.
struct TaitEos {
    static constexpr int state_size = 0;
    static constexpr std::array<const char*, state_size> state_names{}; // for the output

    SPH_HD void init(const MaterialPoint& p, State state) const;
    SPH_HD void update(const MaterialPoint& p, State state) const;

    Real sound_speed{};  // at the reference density
    Real gamma = 7;      // 7 for water

    void validate() const {
        if (!finite(sound_speed) || sound_speed <= 0) throw std::invalid_argument("invalid Tait sound speed");
        if (!finite(gamma) || gamma <= 0) throw std::invalid_argument("invalid Tait exponent");
    }
};

// Pressure and sound speed, c^2 = dp/drho:
//
//   p = rho0 c0^2 / gamma * ((rho / rho0)^gamma - 1)
//   c = c0 * sqrt((rho / rho0)^(gamma - 1))
//
// Both results are NaN if the density is invalid or a result is too large.
SPH_HD inline void tait_pressure(
    const TaitEos& eos,
    const Real     rho0,
    const Real     rho,
          Real&    pressure,
          Real&    sound_speed) {

    pressure = sound_speed = nan_real;
    if (!finite(rho) || rho <= 0) return;

    const Real ratio     = rho / rho0;
    const Real stiffness = rho0 * eos.sound_speed * eos.sound_speed / eos.gamma;

    const Real p = stiffness * (::pow(ratio, eos.gamma) - 1);
    const Real c = eos.sound_speed * ::sqrt(::pow(ratio, eos.gamma - 1));

    // Infinity must not leave this function: the spall cutoff would set it to zero.
    if (!finite(p) || !finite(c)) return;
    pressure    = p;
    sound_speed = c;
}

SPH_HD inline void TaitEos::init(const MaterialPoint& p, State state) const {
    p.energy = 0;
    update(p, state);
}

SPH_HD inline void TaitEos::update(const MaterialPoint& p, State) const {
    tait_pressure(*this, p.reference_density, p.density, p.pressure, p.sound_speed);
}

} // namespace sph
