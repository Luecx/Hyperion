#pragma once

#include "core/types.hpp"

namespace sph {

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

// Total stress from compression-positive pressure and deviator.
SPH_HD inline Sym3 total_stress(Real pressure, Sym3 s) {
    s.xx -= pressure;
    s.yy -= pressure;
    s.zz -= pressure;
    return s;
}

// Deviatoric hypoelastic predictor with the Jaumann objective stress rate.
// No volumetric elastic term: pressure belongs to the equation of state.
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

} // namespace sph
