#include "core/grid_cell.hpp"
#include "core/smoothing_kernel.hpp"
#include "model.hpp"
#include <iostream>
#include <random>
#include <stdexcept>
#include <algorithm>
using namespace sph;
static void check(bool b,const char* msg) { if(!b) throw std::runtime_error(msg); }
static Key reference_morton(CellCoord c) {
    Key k=0;
    for(int b=0;b<21;++b) {
        k|=(Key((c.x+cell_bias)>>b)&1)<<(3*b);
        k|=(Key((c.y+cell_bias)>>b)&1)<<(3*b+1);
        k|=(Key((c.z+cell_bias)>>b)&1)<<(3*b+2);
    }
    return k;
}
int main() try {
    std::mt19937 rng(42);std::uniform_int_distribution<int>d(-cell_bias,cell_bias-1);
    for(int i=0;i<100000;++i) {
        CellCoord c{d(rng),d(rng),d(rng)}; check(morton(c)==reference_morton(c),"Morton differs from reference");
    }
    check(morton({-cell_bias,-cell_bias,-cell_bias})==0,"lowest key");
    check(morton({cell_bias-1,cell_bias-1,cell_bias-1})==((Key(1)<<63)-1),"highest key");
    check(morton({cell_bias,0,0})==invalid_key,"overflow detection");
    CellCoord c{};check(cell_coordinate({-0.1,0,1.0},{},1,c)&&c.x==-1&&c.y==0&&c.z==1,"negative positions floor");
    check(!cell_coordinate({Real(cell_bias),0,0},{},1,c),"reject out-of-range position");
    check(!cell_coordinate({std::numeric_limits<Real>::quiet_NaN(),0,0},{},1,c),"reject NaN position");
    check(!cell_coordinate({std::numeric_limits<Real>::infinity(),0,0},{},1,c),"reject infinite position");
    const Real h=Real(0.7); double sum=0; constexpr int n=20000;
    for(int i=0;i<n;++i) { Real r=2*h*(i+Real(0.5))/n;sum+=4*double(pi)*r*r*smoothing_kernel(r,h)*2*h/n; }
    check(std::abs(sum-1)<1e-4,"kernel 3D normalization");
    check(smoothing_kernel(2*h,h)==0&&dot(smoothing_kernel_gradient({2*h,0,0},h),smoothing_kernel_gradient({2*h,0,0},h))==0,"compact support");
    Vec3 r{Real(0.4),Real(0.1),Real(-0.2)}; const Real eps=Real(0.0002);
    Vec3 g=smoothing_kernel_gradient(r,h), gm=smoothing_kernel_gradient(r*Real(-1),h);
    check(dot(g+gm,g+gm)<1e-12,"antisymmetric gradient");
    for(int i=0;i<3;++i) {
        Vec3 a=r,b=r;a[i]+=eps;b[i]-=eps;
        Real fd=(smoothing_kernel(std::sqrt(dot(a,a)),h)-smoothing_kernel(std::sqrt(dot(b,b)),h))/(2*eps);
        check(std::abs(fd-g[i])<Real(0.002),"gradient finite difference");
    }
    Mat3 l{};l.a[0][0]=1;Material elastic=ElasticMaterial{1,100,Real(0.25)};
    auto elastic_step=[&](Real p,Sym3 dev,const Mat3& grad){
        Real c=0;check(linear_pressure(*elastic.find<LinearEos>(),grad,Real(0.01),1,p,c),"linear EOS");
        return total_stress(p,deviatoric_trial(dev,grad,elastic.find<LinearElastic>()->shear,Real(0.01)));};
    Sym3 s=elastic_step(0,{},l);
    check(std::abs(s.xx-Real(1.2))<1e-5&&std::abs(s.yy-Real(0.4))<1e-5&&std::abs(s.zz-Real(0.4))<1e-5,"elastic uniaxial strain");
    Mat3 rotation{};rotation.a[0][1]=-1;rotation.a[1][0]=1;
    s=elastic_step(-1,{},rotation);
    check(s.xx==1&&s.yy==1&&s.zz==1&&s.xy==0,"hydrostatic stress rotation");
    Model model;auto m=model.add_material({1,100,Real(0.25)});model.add_particle({{}, {},1,m});
    bool threw=false;try{model.add_particle({{}, {},1,42});}catch(const std::invalid_argument&){threw=true;}check(threw,"model rejects invalid material");
    std::cout<<"PASS: Morton (100,000 random coordinates), boundaries, cubic kernel, elastic update, model in "<<sizeof(Real)*8<<" bit precision\n";
    return 0;
} catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
