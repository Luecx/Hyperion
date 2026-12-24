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

// Historical correction, retained for verification comparisons only.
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

// Production correction: continuously damped pseudoinverse of the symmetric
// moment matrix. For an eigenvalue s, the response is s/(s*s+lambda*lambda).
// No identity fallback: unsupported directions smoothly tend to zero.
// The absolute damping bounds gain; relative damping limits conditioning.
// Scaling is only numerical and does not change the mathematical operator.
SPH_HD inline bool regularized_moment(Sym3 m, Sym3& inverse) {
    inverse={};
    if (!finite(m)) return false;
    constexpr Real absolute=Real(1.0/64.0), relative=Real(0.01);
    Real scale=1;
    for(int i=0;i<3;++i) for(int j=0;j<3;++j) {
        Real a=m.at(i,j); a=a<0?-a:a;
        if(a>scale) scale=a;
    }
    Mat3 a{}, normal{};
    Real norm2=0;
    for(int i=0;i<3;++i) for(int j=0;j<3;++j) {
        a.a[i][j]=m.at(i,j)/scale;
        norm2+=a.a[i][j]*a.a[i][j];
    }
    const Real abs_scaled=absolute/scale;
    const Real lambda2=abs_scaled*abs_scaled+relative*relative*norm2;
    for(int i=0;i<3;++i) for(int j=0;j<=i;++j) {
        Real value=i==j?lambda2:Real(0);
        for(int k=0;k<3;++k) value+=a.a[k][i]*a.a[k][j];
        normal.a[i][j]=normal.a[j][i]=value;
    }

    // Cholesky solve (A^T A + lambda^2 I) X = A^T.
    Mat3 lower{};
    for(int i=0;i<3;++i) for(int j=0;j<=i;++j) {
        Real value=normal.a[i][j];
        for(int k=0;k<j;++k) value-=lower.a[i][k]*lower.a[j][k];
        if(i==j) {
            if(!finite(value) || value<=0) return false;
            lower.a[i][j]=::sqrt(value);
        } else lower.a[i][j]=value/lower.a[j][j];
    }
    Mat3 result{};
    for(int j=0;j<3;++j) {
        Real y[3]{};
        for(int i=0;i<3;++i) {
            Real value=a.a[i][j];
            for(int k=0;k<i;++k) value-=lower.a[i][k]*y[k];
            y[i]=value/lower.a[i][i];
        }
        for(int i=2;i>=0;--i) {
            Real value=y[i];
            for(int k=i+1;k<3;++k) value-=lower.a[k][i]*result.a[k][j];
            result.a[i][j]=value/lower.a[i][i];
        }
    }
    inverse={result.a[0][0]/scale,result.a[1][1]/scale,result.a[2][2]/scale,
        (result.a[0][1]+result.a[1][0])*(Real(0.5)/scale),
        (result.a[0][2]+result.a[2][0])*(Real(0.5)/scale),
        (result.a[1][2]+result.a[2][1])*(Real(0.5)/scale)};
    return finite(inverse);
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
