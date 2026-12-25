#pragma once
#include <array>
#include <math.h>
#include <stdexcept>
#include "materials/deviator.h"
#include "materials/material_point.h"
#include "materials/thermal.h"
#include "math/finite.h"

namespace sph {

// Log-linear, viscoplastic Johnson-Cook strength law (VP=1, RATEOP=0).
// Knows neither the equation of state nor the damage model.
struct JohnsonCook {
    static constexpr int state_size = 1;
    static constexpr std::array<const char*, state_size> state_names{"plastic_strain"}; // for the output

    SPH_HD void init(const MaterialPoint& p, State state) const;
    SPH_HD void update(const MaterialPoint& p, State state) const;

    Real shear{};
    Real A{}, B{}, n{}, C{}, m{};
    Real reference_rate{};
    Thermal thermal{};

    void validate() const {
        for (Real v : {shear,A,B,n,C,m,reference_rate})
            if (!finite(v)) throw std::invalid_argument("nonfinite Johnson-Cook parameter");
        if (shear<=0 || A<=0 || B<0 || n<=0 || C<0 || m<=0 || reference_rate<=0)
            throw std::invalid_argument("invalid Johnson-Cook parameters");
        thermal.validate();
    }
};

SPH_HD inline Real jc_log_rate(Real plastic_rate, Real reference_rate) {
    const Real rate = plastic_rate / reference_rate;
    return rate > 1 ? ::log(rate) : Real(0);
}

SPH_HD inline Real jc_flow_stress(const JohnsonCook& m, Real plastic_strain,
    Real plastic_rate, Real homologous_temperature) {
    const Real hardening = m.A + m.B*::pow(plastic_strain,m.n);
    const Real rate = Real(1) + m.C*jc_log_rate(plastic_rate,m.reference_rate);
    const Real thermal = Real(1) - ::pow(clamp_unit(homologous_temperature),m.m);
    return hardening*rate*thermal;
}

// Radial return with a bracketed solution for effective plastic strain.
// Temperature is held at the supplied material-point value during the return.
// This is a split update, not an LS-DYNA integrator clone.
// stress: deviator, updated in place. plastic_increment: strain added in this step.
// Without a valid result the stress is NaN, the plastic strain stays unchanged and
// the increment is zero, so the damage model cannot replace the NaN.
SPH_HD inline void johnson_cook_update(
    const JohnsonCook& m, Mat3 L, Real dt, Real specific_energy,
    Sym3& stress, Real& plastic_strain, Real& plastic_increment) {
    const Sym3 trial = deviatoric_trial(stress,L,m.shear,dt);
    stress = trial * nan_real;
    plastic_increment = 0;
    if (!finite(dt) || dt <= 0 || !finite(specific_energy) ||
        !finite(plastic_strain) || plastic_strain < 0) return;

    const Real temperature = m.thermal.homologous(specific_energy);
    const Real q = von_mises(trial);
    if (!finite(q)) return;
    const Real initial_yield = jc_flow_stress(m,plastic_strain,0,temperature);
    if (!finite(initial_yield) || initial_yield < 0) return;
    if (q <= initial_yield || q == 0) {
        stress = trial;
        return;
    }

    const Real stiffness = Real(3)*m.shear;
    Real lo = 0, hi = q/stiffness;
    if (!finite(hi) || hi <= 0) return;
    // The yield residual decreases monotonically for nonnegative hardening
    // and rate sensitivity at fixed temperature.
    const int iterations = sizeof(Real) == sizeof(float) ? 26 : 54;
    for (int k=0;k<iterations;++k) {
        const Real mid = lo + (hi-lo)*Real(0.5);
        const Real flow = jc_flow_stress(m,plastic_strain+mid,mid/dt,temperature);
        if (!finite(flow)) return;
        if (q-stiffness*mid > flow) lo = mid;
        else hi = mid;
    }

    const Real increment = lo+(hi-lo)*Real(0.5);
    const Real q_new = q > stiffness*increment ? q-stiffness*increment : Real(0);
    const Sym3 result = trial * (q_new/q);
    if (!finite(result) || !finite(plastic_strain+increment)) return;
    stress = result;
    plastic_strain += increment;
    plastic_increment = increment;
}

SPH_HD inline void JohnsonCook::init(const MaterialPoint&, State state) const {
    state[0] = 0;
}

// Needs the energy. Sets the deviator and the plastic strain of this step.
SPH_HD inline void JohnsonCook::update(const MaterialPoint& p, State state) const {
    // A failed particle carries no shear and does not deform plastically
    if (p.failed) {
        p.deviator          = Sym3{};
        p.plastic_increment = 0;
        return;
    }
    johnson_cook_update(*this, p.velocity_grad, p.dt, p.energy, p.deviator, state[0], p.plastic_increment);
}

} // namespace sph
