#pragma once

#include "core/failure_reason.hpp"

namespace sph {

// Log-linear, viscoplastic Johnson-Cook strength law (VP=1, RATEOP=0).
// The deviatoric stress update is independent of the equation of state.
struct JohnsonCook {
    Real shear{};
    Real A{}, B{}, n{}, C{}, m{};
    Real melt_temperature{}, reference_temperature{}, reference_rate{};
    Real heat_capacity{};
    Real D1{}, D2{}, D3{}, D4{}, D5{}, minimum_fracture_strain{Real(1e-6)};
    Real tensile_pressure{};
};

struct JohnsonCookState {
    Real plastic_strain{};
    Real damage{};
    bool spalled{};
};

SPH_HD inline Real clamp_unit(Real x) {
    return x < 0 ? 0 : (x > 1 ? 1 : x);
}

SPH_HD inline Sym3 deviator(Sym3 s) {
    const Real mean = (s.xx+s.yy+s.zz)/Real(3);
    return {s.xx-mean,s.yy-mean,s.zz-mean,s.xy,s.xz,s.yz};
}

SPH_HD inline Real von_mises(Sym3 s) {
    s = deviator(s);
    return ::sqrt(Real(1.5)*(s.xx*s.xx+s.yy*s.yy+s.zz*s.zz
        + Real(2)*(s.xy*s.xy+s.xz*s.xz+s.yz*s.yz)));
}

SPH_HD inline Sym3 scale_stress(Sym3 s, Real factor) {
    return {s.xx*factor,s.yy*factor,s.zz*factor,s.xy*factor,s.xz*factor,s.yz*factor};
}

SPH_HD inline Real normalized_temperature(const JohnsonCook& m, Real specific_energy) {
    return clamp_unit(specific_energy / (m.heat_capacity *
        (m.melt_temperature-m.reference_temperature)));
}

SPH_HD inline Real jc_log_rate(const JohnsonCook& m, Real plastic_rate) {
    const Real rate = plastic_rate / m.reference_rate;
    return rate > 1 ? ::log(rate) : Real(0);
}

SPH_HD inline Real jc_flow_stress(const JohnsonCook& m, Real plastic_strain,
    Real plastic_rate, Real homologous_temperature) {
    const Real hardening = m.A + m.B*::pow(plastic_strain,m.n);
    const Real rate = Real(1) + m.C*jc_log_rate(m,plastic_rate);
    const Real thermal = Real(1) - ::pow(clamp_unit(homologous_temperature),m.m);
    return hardening*rate*thermal;
}

// Deviatoric elastic predictor with the same Jaumann objective stress rate
// as the original elastic model. No volumetric elastic term is added.
SPH_HD inline Sym3 deviatoric_trial(Sym3 old, const Mat3& L, Real G, Real dt) {
    old = deviator(old);
    Mat3 next{};
    for (int i=0;i<3;++i) {
        for (int j=0;j<3;++j) {
            Real rate = G*(L.a[i][j]+L.a[j][i]);
            for (int k=0;k<3;++k) {
                Real wik = Real(0.5)*(L.a[i][k]-L.a[k][i]);
                Real wkj = Real(0.5)*(L.a[k][j]-L.a[j][k]);
                rate += wik*old.at(k,j)-old.at(i,k)*wkj;
            }
            next.a[i][j] = old.at(i,j)+dt*rate;
        }
    }
    return deviator({next.a[0][0],next.a[1][1],next.a[2][2],
        (next.a[0][1]+next.a[1][0])*Real(0.5),
        (next.a[0][2]+next.a[2][0])*Real(0.5),
        (next.a[1][2]+next.a[2][1])*Real(0.5)});
}

// Radial return with a bracketed solution for effective plastic strain.
// Temperature and pressure are held at the supplied material-point values
// during the return. This is a split update, not an LS-DYNA integrator clone.
SPH_HD inline bool johnson_cook_update(
    const JohnsonCook& m, const Mat3& L, Real dt,
    Real pressure, Real specific_energy, Sym3 old,
    JohnsonCookState& state, Sym3& deviatoric_stress, FailureReason* reason = nullptr) {
    if (!finite(dt) || dt <= 0 || !finite(pressure) || !finite(specific_energy) ||
        !finite(state.plastic_strain) || state.plastic_strain < 0 ||
        !finite(state.damage) || state.damage < 0) return fail(reason,FailureReason::jc_input);

    if (state.spalled || pressure < m.tensile_pressure) {
        state.spalled = true;
        deviatoric_stress = {};
        return true;
    }
    if (state.damage >= 1) {
        deviatoric_stress = {};
        return true;
    }

    const Real temperature = normalized_temperature(m,specific_energy);
    const Sym3 trial = deviatoric_trial(old,L,m.shear,dt);
    const Real q = von_mises(trial);
    if (!finite(q)) return fail(reason,FailureReason::jc_trial_stress);
    const Real initial_yield = jc_flow_stress(m,state.plastic_strain,0,temperature);
    if (!finite(initial_yield) || initial_yield < 0) return fail(reason,FailureReason::jc_initial_yield);
    if (q <= initial_yield || q == 0) {
        deviatoric_stress = trial;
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
        const Real flow = jc_flow_stress(m,state.plastic_strain+mid,mid/dt,temperature);
        if (!finite(flow)) return fail(reason,FailureReason::jc_flow_stress);
        if (q-stiffness*mid > flow) lo = mid;
        else hi = mid;
    }

    const Real increment = lo+(hi-lo)*Real(0.5);
    const Real q_new = q > stiffness*increment ? q-stiffness*increment : Real(0);
    state.plastic_strain += increment;
    deviatoric_stress = scale_stress(trial,q_new/q);

    // Non-eroding damage: retain mass and density, stop carrying shear
    // after damage=1. Hydrostatic spall is a separate state.
    if (m.D1 != 0 || m.D2 != 0 || m.D3 != 0 || m.D4 != 0 || m.D5 != 0) {
        Real fracture = m.D1;
        if (m.D2 != 0) {
            // At zero equivalent stress a nonzero triaxiality law is
            // singular; require an explicitly regularized model instead.
            if (m.D3 != 0 && q_new <= 0) return fail(reason,FailureReason::jc_fracture_singularity);
            const Real ratio = m.D3 != 0 ? pressure/q_new : Real(0);
            const Real d3 = m.D3 < 0 ? -m.D3 : m.D3;
            fracture += m.D2*::exp(d3*ratio);
        }
        fracture *= (Real(1)+m.D4*jc_log_rate(m,increment/dt)) *
            (Real(1)+m.D5*temperature);
        if (!finite(fracture)) return fail(reason,FailureReason::jc_fracture_strain);
        if (fracture < m.minimum_fracture_strain) fracture = m.minimum_fracture_strain;
        state.damage = clamp_unit(state.damage + increment/fracture);
        if (state.damage >= 1) deviatoric_stress = {};
    }

    return (finite(deviatoric_stress) && finite(state.plastic_strain) && finite(state.damage)) ||
        fail(reason,FailureReason::jc_result);
}

} // namespace sph
