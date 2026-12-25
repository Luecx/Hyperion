#pragma once
#include <array>
#include <math.h>
#include <stdexcept>
#include "materials/material_point.h"
#include "math/finite.h"

namespace sph {

// Mie-Gruneisen EOS (LS-DYNA EOS type 4). Compression-positive pressure.
// The solver stores specific internal energy; the EOS uses energy per initial volume.
struct Gruneisen {
    static constexpr int state_size = 0;
    static constexpr std::array<const char*, state_size> state_names{}; // for the output

    SPH_HD void init(const MaterialPoint& p, State state) const;
    SPH_HD void update(const MaterialPoint& p, State state) const;

    Real c{}, s1{}, s2{}, s3{};
    Real gamma0{}, a{};
    Real e0{}; // initial energy per reference volume

    void validate() const {
        for (Real v : {c,s1,s2,s3,gamma0,a,e0})
            if (!finite(v)) throw std::invalid_argument("nonfinite Gruneisen parameter");
        if (c <= 0) throw std::invalid_argument("invalid Gruneisen sound speed");
    }
};

// Pressure and isentropic bulk sound speed,
//     c^2 = dp/drho|_e + (p/rho^2) dp/de|_rho.
// The linear tension branch can lose stability in strong expansion; the speed is zero there.
// Both results are NaN if the input is invalid or the law has no solution.
SPH_HD inline void gruneisen_pressure(
    const Gruneisen& eos, Real rho0, Real rho, Real specific_energy,
    Real& pressure, Real& sound_speed) {
    pressure = sound_speed = nan_real;
    if (!finite(rho0) || rho0 <= 0) return;
    if (!finite(rho) || rho <= 0) return;
    if (!finite(specific_energy)) return;

    const Real mu = rho / rho0 - Real(1);
    const Real energy = rho0 * specific_energy;
    const Real bulk = rho0 * eos.c * eos.c;
    Real cold = bulk * mu;
    Real cold_slope = bulk; // d(cold)/d(mu)
    if (mu > 0) {
        const Real x = mu / (Real(1) + mu);
        const Real denominator = Real(1) - (eos.s1 - Real(1))*mu
            - eos.s2*mu*x - eos.s3*mu*x*x;
        // Beyond the compression pole the constitutive law is invalid.
        if (!finite(denominator) || denominator <= 0) return;
        const Real numerator = Real(1) + (Real(1) - eos.gamma0/Real(2))*mu
            - eos.a*mu*mu/Real(2);
        const Real numerator_slope = Real(1) - eos.gamma0/Real(2) - eos.a*mu;
        const Real denominator_slope = -(eos.s1 - Real(1))
            - eos.s2*x*(Real(2)-x) - eos.s3*x*x*(Real(3)-Real(2)*x);
        const Real square = denominator*denominator;
        cold *= numerator / square;
        cold_slope = bulk*(numerator + mu*numerator_slope
            - Real(2)*mu*numerator*denominator_slope/denominator) / square;
    }
    const Real gamma = eos.gamma0 + eos.a*mu;
    const Real p = cold + gamma*energy;
    const Real c2 = (cold_slope + eos.a*energy)/rho0 + p*gamma*rho0/(rho*rho);
    const Real c = c2 > 0 ? ::sqrt(c2) : Real(0);
    // Infinity must not leave this function: the spall cutoff would set it to zero.
    if (!finite(p) || !finite(c)) return;
    pressure = p;
    sound_speed = c;
}

SPH_HD inline void Gruneisen::init(const MaterialPoint& p, State state) const {
    p.energy = e0 / p.reference_density;
    update(p, state);
}

SPH_HD inline void Gruneisen::update(const MaterialPoint& p, State) const {
    gruneisen_pressure(*this, p.reference_density, p.density, p.energy, p.pressure, p.sound_speed);
}

} // namespace sph
