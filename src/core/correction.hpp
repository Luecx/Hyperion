#pragma once
#include "core/types.hpp"

namespace sph {

SPH_HD inline Sym3 identity_sym() { return {1,1,1,0,0,0}; }

// Symmetric moment: sum (m_j/rho_i) (x_j-x_i) ⊗ grad_i W_ij.
// A radial kernel makes this matrix symmetric. The weighting must match
// the existing uncorrected velocity gradient (m_j/rho_i).
SPH_HD inline void add_moment(Sym3& m, Vec3 d, Vec3 g, Real w) {
    m.xx -= w*d.x*g.x; m.yy -= w*d.y*g.y; m.zz -= w*d.z*g.z;
    m.xy -= Real(0.5)*w*(d.x*g.y+d.y*g.x);
    m.xz -= Real(0.5)*w*(d.x*g.z+d.z*g.x);
    m.yz -= Real(0.5)*w*(d.y*g.z+d.z*g.y);
}

// Scale before inverting; refuse to amplify a nearly rank-deficient support.
// A flagged particle falls back to the original uncorrected operator.
// Thresholds are numerical safeguards, not a physical damage criterion.
SPH_HD inline bool invert_moment(Sym3 m, Sym3& inverse) {
    inverse=identity_sym();
    if(!finite(m)) return false;
    Real scale=m.xx;
    if(m.yy>scale) scale=m.yy;
    if(m.zz>scale) scale=m.zz;
    if(scale<=Real(1e-8)) return false;
    Real a=m.xx/scale,b=m.yy/scale,c=m.zz/scale;
    Real d=m.xy/scale,e=m.xz/scale,f=m.yz/scale;
    Real aa=b*c-f*f, bb=a*c-e*e, cc=a*b-d*d;
    Real dd=e*f-c*d, ee=d*f-b*e, ff=d*e-a*f;
    Real determinant=a*aa+d*dd+e*ee;
    if(!finite(determinant)||a<=0||cc<=0||determinant<=Real(1e-6)) return false;
    Real factor=Real(1)/(determinant*scale);
    Sym3 candidate{aa*factor,bb*factor,cc*factor,dd*factor,ee*factor,ff*factor};
    if(!finite(candidate)) return false;
    // Bound a matrix norm to avoid huge corrections on sparse/degenerate supports.
    Real norm_inf=0;
    for(int i=0;i<3;++i) {
        Real row=0; for(int j=0;j<3;++j) {Real x=candidate.at(i,j); row+=x<0?-x:x;}
        if(row>norm_inf) norm_inf=row;
    }
    if(norm_inf>Real(32)) return false;
    inverse=candidate;
    return true;
}

SPH_HD inline Mat3 right_multiply_sym(const Mat3& a, Sym3 b) {
    Mat3 result{};
    for(int i=0;i<3;++i) for(int j=0;j<3;++j) for(int k=0;k<3;++k)
        result.a[i][j]+=a.a[i][k]*b.at(k,j);
    return result;
}

// Weighted stress for the adjoint pair operator: S_i = sigma_i B_i / rho_i^2.
// Generally NOT a symmetric matrix even though sigma and B are symmetric.
SPH_HD inline Mat3 weighted_stress(Sym3 stress, Sym3 correction, Real rho) {
    Mat3 result{};
    Real inv_rho=Real(1)/rho, scale=inv_rho*inv_rho;
    for(int i=0;i<3;++i) for(int j=0;j<3;++j) for(int k=0;k<3;++k)
        result.a[i][j]+=scale*stress.at(i,k)*correction.at(k,j);
    return result;
}

SPH_HD inline Vec3 pair_matvec(const Mat3& a,const Mat3& b,Vec3 v) {
    Vec3 result{};
    for(int i=0;i<3;++i) for(int j=0;j<3;++j)
        result[i]+=(a.a[i][j]+b.a[i][j])*v[j];
    return result;
}
} // namespace sph
