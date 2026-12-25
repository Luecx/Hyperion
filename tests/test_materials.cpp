#include "core/smoothing_kernel.hpp"
#include "core/viscosity.hpp"
#include "materials/gruneisen.hpp"
#include "materials/johnson_cook.hpp"
#include "materials/johnson_cook_damage.hpp"
#include "materials/linear_elastic.hpp"
#include "materials/linear_eos.hpp"
#include "materials/spall.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>

using namespace sph;

void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

bool close(Real a, Real b, Real tolerance = Real(1e-5)) {
    return std::abs(a-b) <= tolerance * std::max(Real(1),std::abs(b));
}

template<class F>
bool rejects(F f) {
    try { f(); } catch (const std::invalid_argument&) { return true; }
    return false;
}

int main() try {
    Gruneisen eos{2,Real(1.2),0,0,Real(1.5),Real(0.2),0};
    Real p = 0, c = 0;
    require(gruneisen_pressure(eos,1,1,0,p,c) && p==0 && close(c,2),"reference EOS state");
    require(gruneisen_pressure(eos,1,Real(0.9),0,p,c) && close(p,Real(-0.4)),"EOS expansion");
    require(gruneisen_pressure(eos,1,1,2,p,c) && close(p,3),"EOS energy");
    require(gruneisen_pressure(eos,1,Real(1.1),0,p,c) && close(p,Real(0.4096/0.9604)),"EOS compression");
    FailureReason reason=FailureReason::none;
    require(!gruneisen_pressure(eos,1,0,0,p,c,&reason) && reason==FailureReason::density,"EOS invalid density");
    require(!gruneisen_pressure(eos,1,100,0,p,c,&reason) && reason==FailureReason::eos_compression_pole,"EOS compression pole");

    // Sound speed against a finite difference along the isentrope, de = p/rho^2 drho.
    const Gruneisen full{2,Real(1.2),Real(0.1),Real(0.05),Real(1.5),Real(0.2),0};
    for (Real rho : {Real(1.8),Real(2.5),Real(3)}) {
        const Real e = Real(0.7), d = sizeof(Real)==sizeof(float) ? Real(4e-3) : Real(1e-5);
        Real middle=0, high=0, low=0, unused=0;
        require(gruneisen_pressure(full,2,rho,e,middle,c),"EOS state");
        const Real de = middle/(rho*rho)*d;
        require(gruneisen_pressure(full,2,rho+d,e+de,high,unused) &&
            gruneisen_pressure(full,2,rho-d,e-de,low,unused),"EOS neighbors");
        require(close(c*c,(high-low)/(2*d),Real(2e-3)),"EOS sound speed");
    }

    JohnsonCook m{};
    m.shear=10; m.A=1; m.B=2; m.n=Real(0.5); m.C=Real(0.02); m.m=1;
    m.reference_rate=1; m.thermal={2,1000,300};

    require(close(jc_flow_stress(m,0,0,0),1),"JC static yield");
    require(jc_flow_stress(m,Real(0.1),10,0)>jc_flow_stress(m,Real(0.1),1,0),"JC rate");
    require(jc_flow_stress(m,Real(0.1),1,1)==0,"JC melt");
    Sym3 stress{};
    Real strain=0, increment=0;
    Mat3 L{};
    L.a[0][1]=L.a[1][0]=Real(0.001);
    require(johnson_cook_update(m,L,1,0,stress,strain,increment),"elastic update");
    require(strain==0 && increment==0 && close(stress.xy,Real(0.02)),"elastic predictor");
    L.a[0][1]=L.a[1][0]=1;
    stress={};
    require(johnson_cook_update(m,L,1,0,stress,strain,increment),"plastic update");
    require(strain>0 && increment==strain,"plastic history");
    require(close(von_mises(stress),jc_flow_stress(m,strain,strain,0),Real(3e-5)),"return residual");
    Real invalid=-1;
    require(!johnson_cook_update(m,L,1,0,stress,invalid,increment,&reason) &&
        reason==FailureReason::jc_input,"JC invalid history reason");

    JohnsonCookDamage damage_law{};
    damage_law.D1=Real(2.5); damage_law.reference_rate=1; damage_law.thermal=m.thermal;
    Real damage=0;
    require(johnson_cook_damage_update(damage_law,1,0,0,stress,strain,damage) && close(damage,strain/Real(2.5)),"damage");
    const Real before=damage;
    require(johnson_cook_damage_update(damage_law,1,0,0,stress,0,damage) && damage==before,"damage without plastic flow");
    damage_law.D1=Real(0.01);
    require(johnson_cook_damage_update(damage_law,1,0,0,stress,strain,damage) && damage==1,"damage saturates");
    damage=-1;
    require(!johnson_cook_damage_update(damage_law,1,0,0,stress,strain,damage,&reason) &&
        reason==FailureReason::damage_input,"damage invalid history");
    damage=0; damage_law.D2=1; damage_law.D3=-1;
    require(!johnson_cook_damage_update(damage_law,1,1,0,{},strain,damage,&reason) &&
        reason==FailureReason::damage_singularity,"damage triaxiality singularity");

    const SpallCutoff spall{-3};
    unsigned char failed=0;
    p=-2; spall_update(spall,p,failed);
    require(p==-2 && !failed,"tension below the limit");
    p=-4; spall_update(spall,p,failed);
    require(p==0 && failed==failed_spall,"spall state");
    p=1; spall_update(spall,p,failed);
    require(p==1 && failed==failed_spall,"spalled material still carries compression");
    failed=failed_damage; p=-2; spall_update(spall,p,failed);
    require(p==-2,"damage alone must not remove tension");

    // Artificial viscosity: approach only, always heating.
    const Viscosity q{1,2};
    const Vec3 d{1,0,0}, approaching{-1,0,0};
    require(viscous_pair(q,d,{1,0,0},1,1,1)==0 && viscous_pair(q,d,{0,1,0},1,1,1)==0,"viscosity without approach");
    require(viscous_pair(q,d,approaching,1,1,1)>0 && dot(approaching,smoothing_kernel_gradient(d,1))>0,"viscous heating");

    // Materials are assembled at runtime from independent models.
    Material fluid(1);
    fluid.use(eos);
    fluid.validate();
    require(fluid.find<Gruneisen>() && !fluid.has(Phase::strength) && !fluid.find<LinearEos>(),"material without strength");
    require(rejects([&]{ fluid.use(LinearEos{1}); }),"two equations of state accepted");
    require(rejects([&]{ Material(1).use(m).validate(); }),"material without EOS accepted");
    require(rejects([&]{ fluid.use(damage_law).validate(); }),"damage without strength accepted");
    require(rejects([&]{ Material(1).use(SpallCutoff{1}); }),"positive tensile limit accepted");
    require(Material(2).use(Gruneisen{2,0,0,0,1,0,3}).initial_energy()==Real(1.5),"initial energy");

    std::cout << "PASS: EOS, sound speed, strength, damage, spall, viscosity, material assembly\n";
    return 0;
} catch(const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
