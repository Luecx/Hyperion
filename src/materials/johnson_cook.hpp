#pragma once

#include "core/failure_reason.hpp"
#include "materials/deviator.hpp"
#include "materials/material.hpp"
#include "materials/thermal.hpp"

namespace sph {

// Log-linear, viscoplastic Johnson-Cook strength law (VP=1, RATEOP=0).
// Knows neither the equation of state nor the damage model.
struct JohnsonCook {
    static constexpr Phase phase = Phase::strength;
    static constexpr const char* name = "johnson_cook";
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
SPH_HD inline bool johnson_cook_update(
    const JohnsonCook& m, const Mat3& L, Real dt, Real specific_energy,
    Sym3& stress, Real& plastic_strain, Real& plastic_increment, FailureReason* reason = nullptr) {
    plastic_increment = 0;
    if (!finite(dt) || dt <= 0 || !finite(specific_energy) ||
        !finite(plastic_strain) || plastic_strain < 0) return fail(reason,FailureReason::jc_input);

    const Real temperature = m.thermal.homologous(specific_energy);
    const Sym3 trial = deviatoric_trial(stress,L,m.shear,dt);
    const Real q = von_mises(trial);
    if (!finite(q)) return fail(reason,FailureReason::jc_trial_stress);
    const Real initial_yield = jc_flow_stress(m,plastic_strain,0,temperature);
    if (!finite(initial_yield) || initial_yield < 0) return fail(reason,FailureReason::jc_initial_yield);
    if (q <= initial_yield || q == 0) {
        stress = trial;
        return true;
    }

    const Real stiffness = Real(3)*m.shear;
    Real lo = 0, hi = q/stiffness;
    if (!finite(hi) || hi <= 0) return fail(reason,FailureReason::jc_return_bracket);
    // The yield residual decreases monotonically for nonnegative hardening
    // and rate sensitivity at fixed temperature.
    const int iterations = sizeof(Real) == sizeof(float) ? 26 : 54;
    for (int k=0;k<iterations;++k) {
        const Real mid = lo + (hi-lo)*Real(0.5);
        const Real flow = jc_flow_stress(m,plastic_strain+mid,mid/dt,temperature);
        if (!finite(flow)) return fail(reason,FailureReason::jc_flow_stress);
        if (q-stiffness*mid > flow) lo = mid;
        else hi = mid;
    }

    const Real increment = lo+(hi-lo)*Real(0.5);
    const Real q_new = q > stiffness*increment ? q-stiffness*increment : Real(0);
    plastic_strain += increment;
    plastic_increment = increment;
    stress = scale_stress(trial,q_new/q);

    return (finite(stress) && finite(plastic_strain)) || fail(reason,FailureReason::jc_result);
}

} // namespace sph
