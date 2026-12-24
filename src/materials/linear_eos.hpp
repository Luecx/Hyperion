#pragma once

#include "core/failure_reason.hpp"
#include "materials/material.hpp"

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

SPH_HD inline bool linear_pressure(const LinearEos& eos, const Mat3& L, Real dt, Real rho,
    Real& pressure, Real& sound_speed, FailureReason* reason = nullptr) {
    if (!finite(rho) || rho <= 0) return fail(reason,FailureReason::density);
    pressure -= dt*eos.bulk*trace(L);
    sound_speed = ::sqrt(eos.bulk/rho);
    return finite(pressure) || fail(reason,FailureReason::eos_pressure);
}

} // namespace sph
