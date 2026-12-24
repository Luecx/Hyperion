#pragma once
#include <cmath>
#include <cstdint>
#include <limits>

#ifdef __CUDACC__
#define SPH_HD __host__ __device__
#else
#define SPH_HD
#endif

namespace sph {
#ifdef SPH_DOUBLE
using Real = double;
#else
using Real = float;
#endif
using Index = uint32_t;
using Key = uint64_t;
constexpr Key invalid_key = ~Key(0);
constexpr Real pi = Real(3.14159265358979323846);
constexpr Real max_real = std::numeric_limits<Real>::max();

struct Vec3 {
    Real x{}, y{}, z{};
    SPH_HD Real operator[](int i) const { return i==0?x:i==1?y:z; }
    SPH_HD Real& operator[](int i) { return i==0?x:i==1?y:z; }
};
SPH_HD inline Vec3 operator+(Vec3 a, Vec3 b) { return {a.x+b.x,a.y+b.y,a.z+b.z}; }
SPH_HD inline Vec3 operator-(Vec3 a, Vec3 b) { return {a.x-b.x,a.y-b.y,a.z-b.z}; }
SPH_HD inline Vec3 operator*(Vec3 a, Real b) { return {a.x*b,a.y*b,a.z*b}; }
SPH_HD inline Vec3 operator/(Vec3 a, Real b) { return a*(Real(1)/b); }
SPH_HD inline Real dot(Vec3 a,Vec3 b) { return a.x*b.x+a.y*b.y+a.z*b.z; }
SPH_HD inline bool finite(Real x) { return x<=max_real && x>=-max_real; }
SPH_HD inline bool finite(Vec3 a) { return finite(a.x)&&finite(a.y)&&finite(a.z); }
struct Sym3 {
    Real xx{},yy{},zz{},xy{},xz{},yz{};
    SPH_HD Real at(int i,int j) const {
        if(i==j) return i==0?xx:i==1?yy:zz;
        if(i+j==1) return xy;
        if(i+j==2) return xz;
        return yz;
    }
};
SPH_HD inline Vec3 mul(Sym3 s,Vec3 v) {
    return {s.xx*v.x+s.xy*v.y+s.xz*v.z,s.xy*v.x+s.yy*v.y+s.yz*v.z,s.xz*v.x+s.yz*v.y+s.zz*v.z};
}
SPH_HD inline bool finite(Sym3 s) {
    return finite(s.xx)&&finite(s.yy)&&finite(s.zz)&&finite(s.xy)&&finite(s.xz)&&finite(s.yz);
}
struct Mat3 { Real a[3][3]{}; };
SPH_HD inline Real trace(const Mat3& a) { return a.a[0][0]+a.a[1][1]+a.a[2][2]; }
SPH_HD inline void outer_add(Mat3& a,Vec3 u,Vec3 v,Real scale) {
    for(int i=0;i<3;++i) for(int j=0;j<3;++j) a.a[i][j]+=scale*u[i]*v[j];
}
SPH_HD inline Real stress_power(Sym3 stress,const Mat3& l) {
    Real r=0; for(int i=0;i<3;++i) for(int j=0;j<3;++j) r+=stress.at(i,j)*l.a[i][j]; return r;
}
// Hypoelastic isotropic material, Jaumann objective stress rate.
SPH_HD inline Sym3 elastic_update(Sym3 s,const Mat3& l,Real E,Real nu,Real dt) {
    const Real G=E/(2*(1+nu)), lambda=E*nu/((1+nu)*(1-2*nu));
    const Real volumetric=lambda*trace(l);
    Mat3 next{};
    for(int i=0;i<3;++i) for(int j=0;j<3;++j) {
        Real rate=G*(l.a[i][j]+l.a[j][i])+(i==j?volumetric:Real(0));
        for(int k=0;k<3;++k) {
            Real wik=Real(0.5)*(l.a[i][k]-l.a[k][i]);
            Real wkj=Real(0.5)*(l.a[k][j]-l.a[j][k]);
            rate+=wik*s.at(k,j)-s.at(i,k)*wkj;
        }
        next.a[i][j]=s.at(i,j)+dt*rate;
    }
    return {next.a[0][0],next.a[1][1],next.a[2][2],
            (next.a[0][1]+next.a[1][0])*Real(0.5),
            (next.a[0][2]+next.a[2][0])*Real(0.5),
            (next.a[1][2]+next.a[2][1])*Real(0.5)};
}
// Three-dimensional cubic B-spline, support radius 2h, derivative wrt x_i.
SPH_HD inline Real kernel(Real r,Real h) {
    Real q=r/h; if(q>=2) return 0;
    Real f=q<1?1-Real(1.5)*q*q+Real(0.75)*q*q*q:Real(0.25)*(2-q)*(2-q)*(2-q);
    return f/(pi*h*h*h);
}
SPH_HD inline Vec3 grad_kernel(Vec3 delta,Real h) {
    Real r2=dot(delta,delta);
    if(r2<=0 || r2>=4*h*h) return {};
    Real r=::sqrt(r2), q=r/h;
    Real f=q<1?(-3*q+Real(2.25)*q*q):(-Real(0.75)*(2-q)*(2-q));
    return delta*(f/(pi*h*h*h*h*r));
}
struct CellCoord { int x,y,z; };
constexpr int cell_bias=1<<20;
SPH_HD inline bool valid(CellCoord c) {
    return c.x>=-cell_bias&&c.x<cell_bias&&c.y>=-cell_bias&&c.y<cell_bias&&c.z>=-cell_bias&&c.z<cell_bias;
}
// 21 bits per axis; injective Morton code, not a hash. Bit 63 remains zero.
SPH_HD inline Key spread21(Key x) {
    x &= 0x1fffffULL;
    x = (x | (x << 32)) & 0x1f00000000ffffULL;
    x = (x | (x << 16)) & 0x1f0000ff0000ffULL;
    x = (x | (x << 8))  & 0x100f00f00f00f00fULL;
    x = (x | (x << 4))  & 0x10c30c30c30c30c3ULL;
    x = (x | (x << 2))  & 0x1249249249249249ULL;
    return x;
}
SPH_HD inline Key morton(CellCoord c) {
    if(!valid(c)) return invalid_key;
    return spread21(Key(c.x+cell_bias)) | (spread21(Key(c.y+cell_bias))<<1) | (spread21(Key(c.z+cell_bias))<<2);
}
SPH_HD inline bool cell_coordinate(Vec3 p,Vec3 origin,Real width,CellCoord& c) {
    Vec3 a=(p-origin)/width;
    if(!finite(a)||a.x<-cell_bias||a.x>=cell_bias||a.y<-cell_bias||a.y>=cell_bias||a.z<-cell_bias||a.z>=cell_bias) return false;
    c={int(::floor(a.x)),int(::floor(a.y)),int(::floor(a.z))};
    return true;
}
} // namespace sph
