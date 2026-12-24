#include "solver/solver.hpp"
#include "materials/models.hpp"
#include <cuda_runtime_api.h>
#include <stdexcept>
#include <iostream>
#include <cmath>
#include <cstdlib>
#include <algorithm>
using namespace sph;
void require(bool b,const char* msg){if(!b)throw std::runtime_error(msg);}
void setting(const char* key,const char* value) {
#ifdef _WIN32
    if(_putenv_s(key,value)!=0) throw std::runtime_error("cannot set environment");
#else
    if(setenv(key,value,1)!=0) throw std::runtime_error("cannot set environment");
#endif
}
std::vector<ResultParticle> ordered(Solver& s) {
    auto p=s.download();std::sort(p.begin(),p.end(),[](auto a,auto b){return a.id<b.id;}); return p;
}
int main() try {
    int devices=0;if(cudaGetDeviceCount(&devices)!=cudaSuccess||devices==0){std::cout<<"SKIP: no CUDA device\n";return 77;}
    setting("SPH_LOG_EVERY","0");setting("SPH_RENORMALIZE","1");
    setting("SPH_REUSE","1");setting("SPH_CACHE_GRADIENT","0");setting("SPH_SKIN","0.1");setting("SPH_CHECK_EVERY","64");
    // Translation exceeds the skin several times within a dispatch batch. Checks
    // that skipped scheduled steps are retried and the physical clock is correct.
    Model m;auto a=m.add_material({1,100,Real(0.25)});auto b=m.add_material({2,200,Real(0.25)});
    Real dx=Real(0.2),dt=Real(0.01);Vec3 velocity{Real(0.5),Real(-0.2),Real(0.1)};
    for(int i=0;i<27;++i){Index j=i%2?a:b;Real rho=m.materials()[j].density();m.add_particle({{dx*(i%3),dx*((i/3)%3),dx*(i/9)},velocity,rho*dx*dx*dx,j});}
    Solver s(m,{Real(0.26),dt});s.run(35);auto p=ordered(s);
    require(p.size()==m.particles().size(),"particle count changed");
    for(auto& q:p){auto original=m.particles()[q.id];Vec3 expected=original.position+velocity*(35*dt);
        require(dot(q.x-expected,q.x-expected)<Real(1e-10),"rigid translation step accounting incorrect");
        require(dot(q.v-velocity,q.v-velocity)<Real(1e-12),"velocity changed under translation");
        require(q.material==original.material&&q.mass==original.mass,"material/id mapping not preserved");
        require(q.rho==m.materials()[q.material].density()&&q.stress.xx==0&&q.stress.yy==0&&q.stress.zz==0&&q.stress.xy==0&&q.stress.xz==0&&q.stress.yz==0&&q.energy==0,"rigid motion changed material state");}
    // Deforming lattice: compare exact grid, reusable Verlet, and cached gradients.
    // Uses a spatially nonconstant velocity and an additional rigid translation to force invalidation.
    Model strain;auto mat=strain.add_material({1,100,Real(0.25)});
    dx=Real(0.1);dt=Real(0.0005);
    for(int i=0;i<125;++i){Vec3 x{dx*(i%5),dx*((i/5)%5),dx*(i/25)};strain.add_particle({x,{Real(0.1)+Real(0.02)*(x.x-Real(0.2)),0,0},dx*dx*dx,mat});}
    setting("SPH_SKIN","0.001"); // deliberately small safety buffer; exercises rebuild, no-op and retry
    setting("SPH_REUSE","0");Solver direct(strain,{Real(0.13),dt});direct.run(20);auto ref=ordered(direct);
    setting("SPH_REUSE","1");Solver reused(strain,{Real(0.13),dt});reused.run(20);auto v=ordered(reused);
    setting("SPH_CACHE_GRADIENT","1");Solver cached(strain,{Real(0.13),dt});cached.run(20);auto w=ordered(cached);
    bool stressed=false;
    for(size_t i=0;i<ref.size();++i){auto check=[&](auto q){auto r=ref[i];
        require(q.id==r.id&&q.material==r.material&&q.mass==r.mass,"particle mapping changed");
        require(dot(q.x-r.x,q.x-r.x)<Real(1e-10),"reuse position differs from fresh CSR");
        require(dot(q.v-r.v,q.v-r.v)<Real(1e-10),"reuse velocity differs from fresh CSR");
        require(std::abs(q.rho-r.rho)<Real(1e-5),"reuse density differs from fresh CSR");
        for(int a=0;a<3;++a)for(int b=0;b<3;++b)require(std::abs(q.stress.at(a,b)-r.stress.at(a,b))<Real(1e-4),"reuse stress differs from fresh CSR");
        require(std::abs(q.energy-r.energy)<Real(1e-7),"reuse energy differs from fresh CSR");
    };check(v[i]);check(w[i]);stressed=stressed||std::abs(ref[i].stress.xx)>Real(1e-6);}
    require(stressed,"no elastic stress developed");
    // Homogeneous shear: exercise the GPU strength update, material history
    // and spatial reordering without requiring an impact/loading model.
    Model plastic;
    JohnsonCook jc{};
    jc.shear=10; jc.A=Real(0.1); jc.B=1; jc.n=Real(0.5);
    jc.C=Real(0.02); jc.m=1; jc.reference_rate=1; jc.thermal={2,1000,300};
    JohnsonCookDamage damage{};
    damage.D1=Real(2.5); damage.reference_rate=1; damage.thermal=jc.thermal;
    // The order of use() must not matter.
    Index jc_id=plastic.add_material(Material(1).use(damage).use(jc).use(SpallCutoff{-3})
        .use(Gruneisen{2,Real(1.2),0,0,Real(1.5),0,0}));
    for(int i=0;i<125;++i) {
        Vec3 x{dx*(i%5),dx*((i/5)%5),dx*(i/25)};
        plastic.add_particle({x,{x.y,0,0},dx*dx*dx,jc_id});
    }
    setting("SPH_REUSE","0");
    setting("SPH_CACHE_GRADIENT","0");
    Solver shear(plastic,{Real(0.13),Real(0.02)});
    shear.run(1);
    auto before=ordered(shear);
    bool yielded=false;
    for(const auto& q:before) {
        yielded=yielded || q.history.plastic_strain>0;
        require(!q.history.spalled && q.history.damage<1,"unexpected shear failure");
    }
    require(yielded,"no plastic strain developed in shear");
    shear.run(1);
    auto after=ordered(shear);
    for(size_t i=0;i<after.size();++i) {
        require(after[i].id==before[i].id,"JC particle mapping changed");
        require(after[i].history.plastic_strain>=before[i].history.plastic_strain &&
            after[i].history.damage>=before[i].history.damage,"JC history lost during rebuild");
    }

    // Single isolated particle: zero-length CSR and gradient storage, with
    // repeated invalidation due to rigid translation and no stress.
    Model isolated;
    Index solo = isolated.add_material({1,100,Real(0.25)});
    isolated.add_particle({{0,0,0},{Real(0.25),0,0},1,solo});
    setting("SPH_SKIN","0.01");
    setting("SPH_REUSE","1");
    Solver single(isolated,{Real(0.13),Real(0.01)});
    single.run(5);
    auto one=single.download();
    require(one.size()==1 && std::abs(one[0].x.x-Real(0.0125))<Real(1e-6),"empty neighbor list failed");
    require(one[0].rho==1 && one[0].stress.xx==0,"isolated particle state changed");

    std::cout<<"PASS: reusable Verlet step accounting, forced rebuilds, fresh-CSR comparison, optional cached gradients\n";return 0;
} catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}
