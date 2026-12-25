#pragma once
#include <array>
#include <math.h>
#include <stdexcept>
#include "materials/deviator.h"
#include "materials/history.h"
#include "materials/johnson_cook.h"
#include "materials/material_point.h"
#include "materials/thermal.h"
#include "math/finite.h"

namespace sph {

// Johnson-Cook fracture strain with linear accumulation. Non-eroding: a failed
// particle keeps mass and pressure and stops carrying shear.
// Works with any strength model that reports its plastic strain increment.
struct JohnsonCookDamage {
    static constexpr int state_size = 1;
    static constexpr std::array<const char*, state_size> state_names{"damage"}; // for the output

    SPH_HD void init(const MaterialPoint& p, State state) const;
    SPH_HD void update(const MaterialPoint& p, State state) const;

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
// The damage is NaN if there is no valid result.
SPH_HD inline void johnson_cook_damage_update(
    const JohnsonCookDamage& m, Real dt, Real pressure, Real specific_energy,
    Sym3 stress, Real plastic_increment, Real& damage) {
    const Real old = damage;
    if (plastic_increment <= 0 && finite(old) && old >= 0) return;
    damage = nan_real;
    if (!finite(old) || old < 0) return;

    Real fracture = m.D1;
    if (m.D2 != 0) {
        const Real q = von_mises(stress);
        // At zero equivalent stress a nonzero triaxiality law is
        // singular; require an explicitly regularized model instead.
        if (m.D3 != 0 && q <= 0) return;
        const Real ratio = m.D3 != 0 ? pressure/q : Real(0);
        const Real d3 = m.D3 < 0 ? -m.D3 : m.D3;
        fracture += m.D2*::exp(d3*ratio);
    }
    fracture *= (Real(1)+m.D4*jc_log_rate(plastic_increment/dt,m.reference_rate)) *
        (Real(1)+m.D5*m.thermal.homologous(specific_energy));
    if (!finite(fracture)) return;
    if (fracture < m.minimum_fracture_strain) fracture = m.minimum_fracture_strain;
    damage = clamp_unit(old + plastic_increment/fracture);
}

SPH_HD inline void JohnsonCookDamage::init(const MaterialPoint&, State state) const {
    state[0] = 0;
}

// Needs pressure, deviator and plastic strain of this step, so it has to come
// after the equation of state and the strength model.
SPH_HD inline void JohnsonCookDamage::update(const MaterialPoint& p, State state) const {
    if (p.failed) return;

    Real& damage = state[0];
    johnson_cook_damage_update(*this, p.dt, p.pressure, p.energy, p.deviator, p.plastic_increment, damage);

    // check_state() does not see the damage, so an invalid one goes into the stress
    if (!finite(damage)) {
        p.deviator = p.deviator * nan_real;
    } else if (damage >= 1) {
        p.failed |= failed_damage;
        p.deviator = Sym3{};
    }
}

} // namespace sph
