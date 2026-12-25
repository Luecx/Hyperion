#include "solver/solver.h"
#include <cuda_runtime_api.h>
#include <stdexcept>
#include <iostream>
#include <cmath>
#include <algorithm>
using namespace sph;
void require(bool b,const char* msg){if(!b)throw std::runtime_error(msg);}
// Settings of all runs in this test, without the table
Config settings(Real h,Real dt) {
    Config c;
    c.h=h; c.dt=dt; c.log_every=0;
    return c;
}
std::vector<ResultParticle> ordered(Solver& s) {
    auto p=s.download();std::sort(p.begin(),p.end(),[](auto a,auto b){return a.id<b.id;}); return p;
}
// A block between a clamped layer and a moving one, with one layer that can only
// slide. A free particle flies past, so that the sorting really changes the order.
void test_boundary_conditions(bool reuse) {
    const Real dx=Real(0.1), free=nan_real, push=Real(-0.5);
    Model m;
    const Index solid=m.add_material({1,100,Real(0.25)});
    for(int i=0;i<125;++i) {
        const int layer=i%5;
        Particle p{{dx*layer,dx*((i/5)%5),dx*(i/25)},{0,Real(0.2),Real(-0.1)},dx*dx*dx,solid};
        if(layer==0) p.prescribed_velocity={0,0,0};
        if(layer==1) p.prescribed_velocity={0,free,free};
        if(layer==4) p.prescribed_velocity={push,free,0};
        m.add_particle(p);
    }
    m.add_particle({{-2,Real(1.2),0},{20,0,0},dx*dx*dx,solid});

    Config c=settings(Real(0.13),Real(0.001));
    c.reuse=reuse; c.skin=Real(0.01);
    Solver s(m,c);
    const auto start=ordered(s);
    for(const auto& q:start) {
        const Vec3 given=m.particles()[q.id].prescribed_velocity, initial=m.particles()[q.id].velocity;
        for(int k=0;k<3;++k) require(q.v[k]==(sph::finite(given[k])?given[k]:initial[k]),"boundary condition at the start");
    }
    s.run(1);
    const auto first=s.download();
    const int steps=200;
    s.run(steps-1);
    const auto last=s.download();
    bool moved=false;
    for(size_t i=0;i<last.size();++i) moved=moved||last[i].id!=first[i].id;
    require(moved,"particles were never sorted into another order");

    bool stressed=false, slides=false;
    for(const auto& q:ordered(s)) {
        const Particle& p=m.particles()[q.id];
        for(int k=0;k<3;++k) if(sph::finite(p.prescribed_velocity[k])) {
            const Real v=p.prescribed_velocity[k], x=p.position[k]+v*(steps*c.dt);
            require(q.v[k]==v,"prescribed velocity changed");
            require(v==0?q.x[k]==x:std::abs(q.x[k]-x)<Real(1e-5),"wrong prescribed motion");
        }
        const int layer=int(q.id)%5;
        if(q.id<125 && layer==0) stressed=stressed||std::abs(q.stress.xx())>Real(0.1);
        if(q.id<125 && layer==1) slides=slides||(std::abs(q.x.y()-p.position.y())>Real(1e-3)&&q.v.y()!=p.velocity.y());
    }
    require(stressed,"the clamped layer feels no stress");
    require(slides,"free directions do not move or do not react to forces");
}

int main() try {
    int devices=0;if(cudaGetDeviceCount(&devices)!=cudaSuccess||devices==0){std::cout<<"SKIP: no CUDA device\n";return 77;}
    // Translation exceeds the skin several times. Checks that the rebuilds in
    // between neither skip nor repeat a step.
    Model m;auto a=m.add_material({1,100,Real(0.25)});auto b=m.add_material({2,200,Real(0.25)});
    Real dx=Real(0.2),dt=Real(0.01);Vec3 velocity{Real(0.5),Real(-0.2),Real(0.1)};
    for(int i=0;i<27;++i){Index j=i%2?a:b;Real rho=m.materials()[j].density();m.add_particle({{dx*(i%3),dx*((i/3)%3),dx*(i/9)},velocity,rho*dx*dx*dx,j});}
    Solver s(m,settings(Real(0.26),dt));s.run(35);auto p=ordered(s);
    require(p.size()==m.particles().size(),"particle count changed");
    for(auto& q:p){auto original=m.particles()[q.id];Vec3 expected=original.position+velocity*(35*dt);
        require(dot(q.x-expected,q.x-expected)<Real(1e-10),"rigid translation step accounting incorrect");
        require(dot(q.v-velocity,q.v-velocity)<Real(1e-12),"velocity changed under translation");
        require(q.material==original.material&&q.mass==original.mass,"material/id mapping not preserved");
        require(q.rho==m.materials()[q.material].density()&&q.stress.xx()==0&&q.stress.yy()==0&&q.stress.zz()==0&&q.stress.xy()==0&&q.stress.xz()==0&&q.stress.yz()==0&&q.energy==0,"rigid motion changed material state");}
    // Deforming lattice: compare exact grid and reusable Verlet.
    // Uses a spatially nonconstant velocity and an additional rigid translation to force invalidation.
    Model strain;auto mat=strain.add_material({1,100,Real(0.25)});
    dx=Real(0.1);dt=Real(0.0005);
    for(int i=0;i<125;++i){Vec3 x{dx*(i%5),dx*((i/5)%5),dx*(i/25)};strain.add_particle({x,{Real(0.1)+Real(0.02)*(x.x()-Real(0.2)),0,0},dx*dx*dx,mat});}
    Config c=settings(Real(0.13),dt);
    c.skin=Real(0.001); // deliberately small safety buffer; rebuilds often
    c.reuse=false;Solver direct(strain,c);direct.run(20);auto ref=ordered(direct);
    c.reuse=true;Solver reused(strain,c);reused.run(20);auto v=ordered(reused);
    bool stressed=false;
    for(size_t i=0;i<ref.size();++i){auto check=[&](auto q){auto r=ref[i];
        require(q.id==r.id&&q.material==r.material&&q.mass==r.mass,"particle mapping changed");
        require(dot(q.x-r.x,q.x-r.x)<Real(1e-10),"reuse position differs from fresh CSR");
        require(dot(q.v-r.v,q.v-r.v)<Real(1e-10),"reuse velocity differs from fresh CSR");
        require(std::abs(q.rho-r.rho)<Real(1e-5),"reuse density differs from fresh CSR");
        for(int a=0;a<3;++a)for(int b=0;b<3;++b)require(std::abs(q.stress(a,b)-r.stress(a,b))<Real(1e-4),"reuse stress differs from fresh CSR");
        require(std::abs(q.energy-r.energy)<Real(1e-7),"reuse energy differs from fresh CSR");
    };check(v[i]);stressed=stressed||std::abs(ref[i].stress.xx())>Real(1e-6);}
    require(stressed,"no elastic stress developed");
    // Homogeneous shear: exercise the GPU strength update, material history
    // and spatial reordering without requiring an impact/loading model.
    Model plastic;
    JohnsonCook jc{};
    jc.shear=10; jc.A=Real(0.1); jc.B=1; jc.n=Real(0.5);
    jc.C=Real(0.02); jc.m=1; jc.reference_rate=1; jc.thermal={2,1000,300};
    JohnsonCookDamage damage{};
    damage.D1=Real(2.5); damage.reference_rate=1; damage.thermal=jc.thermal;
    Index jc_id=plastic.add_material(Material(1).add(Gruneisen{2,Real(1.2),0,0,Real(1.5),0,0})
        .add(SpallCutoff{-3}).add(jc).add(damage));
    for(int i=0;i<125;++i) {
        Vec3 x{dx*(i%5),dx*((i/5)%5),dx*(i/25)};
        plastic.add_particle({x,{x.y(),0,0},dx*dx*dx,jc_id});
    }
    Config shear_config=settings(Real(0.13),Real(0.02));
    shear_config.reuse=false;
    Solver shear(plastic,shear_config);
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
    Config single_config=settings(Real(0.13),Real(0.01));
    single_config.skin=Real(0.01);
    Solver single(isolated,single_config);
    single.run(5);
    auto one=single.download();
    require(one.size()==1 && std::abs(one[0].x.x()-Real(0.0125))<Real(1e-6),"empty neighbor list failed");
    require(one[0].rho==1 && one[0].stress.xx()==0,"isolated particle state changed");

    test_boundary_conditions(true);
    test_boundary_conditions(false);

    std::cout<<"PASS: reusable Verlet list, forced rebuilds, fresh-CSR comparison, boundary conditions\n";return 0;
} catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}
