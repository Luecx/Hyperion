#pragma once

#include "core/failure_reason.hpp"
#include "materials/johnson_cook.hpp"

namespace sph {

// Johnson-Cook fracture strain with linear accumulation. Non-eroding: a failed
// particle keeps mass and pressure and stops carrying shear.
// Works with any strength model that reports its plastic strain increment.
struct JohnsonCookDamage {
    static constexpr Phase phase = Phase::damage;
    static constexpr const char* name = "johnson_cook_damage";
    Real D1{}, D2{}, D3{}, D4{}, D5{};
    Real minimum_fracture_strain{Real(1e-6)};
    Real reference_rate{};
    Thermal thermal{};

    void validate() const {
        for (Real v : {D1,D2,D3,D4,D5,minimum_fracture_strain,reference_rate})
            if (!finite(v)) throw std::invalid_argument("nonfinite damage parameter");
        if (minimum_fracture_strain<=0 || reference_rate<=0)
            throw std::invalid_argument("invalid damage parameters");
        thermal.validate();
    }
};

// Accumulates damage up to 1. pressure and stress (deviator) are the updated values.
SPH_HD inline bool johnson_cook_damage_update(
    const JohnsonCookDamage& m, Real dt, Real pressure, Real specific_energy,
    Sym3 stress, Real plastic_increment, Real& damage, FailureReason* reason = nullptr) {
    if (!finite(damage) || damage < 0) return fail(reason,FailureReason::damage_input);
    if (plastic_increment <= 0) return true;

    Real fracture = m.D1;
    if (m.D2 != 0) {
        const Real q = von_mises(stress);
        // At zero equivalent stress a nonzero triaxiality law is
        // singular; require an explicitly regularized model instead.
        if (m.D3 != 0 && q <= 0) return fail(reason,FailureReason::damage_singularity);
        const Real ratio = m.D3 != 0 ? pressure/q : Real(0);
        const Real d3 = m.D3 < 0 ? -m.D3 : m.D3;
        fracture += m.D2*::exp(d3*ratio);
    }
    fracture *= (Real(1)+m.D4*jc_log_rate(plastic_increment/dt,m.reference_rate)) *
        (Real(1)+m.D5*m.thermal.homologous(specific_energy));
    if (!finite(fracture)) return fail(reason,FailureReason::damage_fracture_strain);
    if (fracture < m.minimum_fracture_strain) fracture = m.minimum_fracture_strain;
    damage = clamp_unit(damage + plastic_increment/fracture);
    return finite(damage) || fail(reason,FailureReason::damage_result);
}

} // namespace sph
