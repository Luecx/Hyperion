#pragma once

#include "core/types.hpp"

namespace sph {

// Monaghan artificial viscosity. alpha: linear term, damps ringing behind a
// shock. beta: quadratic term, resists interpenetration in strong shocks.
// alpha = beta = 0 disables the interaction.
struct Viscosity {
    Real alpha{1}, beta{2};
    SPH_HD bool enabled() const { return alpha > 0 || beta > 0; }
};

// Pair term Pi_ij, nonzero only for approaching particles.
// d = x_i - x_j, dv = v_i - v_j; rho and c are pair averages.
SPH_HD inline Real viscous_pair(const Viscosity& q, Vec3 d, Vec3 dv, Real h, Real rho, Real c) {
    const Real approach = dot(dv,d);
    if (approach >= 0) return 0;
    const Real mu = h*approach / (dot(d,d) + Real(0.01)*h*h);
    return (-q.alpha*c*mu + q.beta*mu*mu) / rho;
}

} // namespace sph
