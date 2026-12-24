#pragma once

#include "core/types.hpp"

namespace sph {

// Mie-Gruneisen EOS (LS-DYNA EOS type 4). Compression-positive pressure.
// The solver stores specific internal energy; the EOS uses energy per initial volume.
struct Gruneisen {
    Real c{}, s1{}, s2{}, s3{};
    Real gamma0{}, a{};
    Real e0{}; // initial energy per reference volume
};

SPH_HD inline bool gruneisen_pressure(
    const Gruneisen& eos, Real rho0, Real rho,
    Real specific_energy, Real& pressure) {
    if (!finite(rho0) || rho0 <= 0 || !finite(rho) || rho <= 0 ||
        !finite(specific_energy)) return false;

    const Real mu = rho / rho0 - Real(1);
    const Real energy = rho0 * specific_energy;
    const Real bulk = rho0 * eos.c * eos.c;
    Real cold = bulk * mu;
    if (mu > 0) {
        const Real x = mu / (Real(1) + mu);
        const Real denominator = Real(1) - (eos.s1 - Real(1))*mu
            - eos.s2*mu*x - eos.s3*mu*x*x;
        // Beyond the compression pole the constitutive law is invalid.
        if (!finite(denominator) || denominator <= 0) return false;
        const Real numerator = Real(1) + (Real(1) - eos.gamma0/Real(2))*mu
            - eos.a*mu*mu/Real(2);
        cold *= numerator / (denominator*denominator);
    }
    pressure = cold + (eos.gamma0 + eos.a*mu)*energy;
    return finite(pressure);
}

} // namespace sph
