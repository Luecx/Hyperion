#include "math/kernel.h"
#include "sph/viscosity.h"
#include "materials/gruneisen.h"
#include "materials/johnson_cook.h"
#include "materials/johnson_cook_damage.h"
#include "materials/linear_elastic.h"
#include "materials/linear_eos.h"
#include "materials/spall.h"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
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

bool invalid(Real v) { return v != v; }

int main() try {
    Gruneisen eos{2,Real(1.2),0,0,Real(1.5),Real(0.2),0};
    Real p = 0, c = 0;
    gruneisen_pressure(eos,1,1,0,p,c);
    require(p==0 && close(c,2),"reference EOS state");
    gruneisen_pressure(eos,1,Real(0.9),0,p,c);
    require(close(p,Real(-0.4)),"EOS expansion");
    gruneisen_pressure(eos,1,1,2,p,c);
    require(close(p,3),"EOS energy");
    gruneisen_pressure(eos,1,Real(1.1),0,p,c);
    require(close(p,Real(0.4096/0.9604)),"EOS compression");
    const Real inf=std::numeric_limits<Real>::infinity();
    for (Real rho : {Real(0),Real(-1),inf,nan_real}) {
        gruneisen_pressure(eos,1,rho,0,p,c);
        require(invalid(p) && invalid(c),"EOS invalid density");
    }
    for (Real e : {inf,-inf,nan_real}) {
        gruneisen_pressure(eos,1,1,e,p,c);
        require(invalid(p) && invalid(c),"EOS invalid energy");
    }
    gruneisen_pressure(eos,0,1,0,p,c);
    require(invalid(p) && invalid(c),"EOS invalid reference density");
    gruneisen_pressure(eos,1,1,-max_real,p,c); // the pressure would be -infinity
    require(invalid(p) && invalid(c),"EOS pressure overflow");
    gruneisen_pressure(eos,1,100,0,p,c);
    require(invalid(p) && invalid(c),"EOS compression pole");

    Mat3 expansion{};
    expansion(0,0)=1;
    p=0; linear_pressure({1},{},1,0,p,c);
    require(invalid(p) && invalid(c),"linear EOS invalid density");
    p=-max_real; linear_pressure({max_real},expansion,1,1,p,c); // would be -infinity
    require(invalid(p) && invalid(c),"linear EOS pressure overflow");

    // Sound speed against a finite difference along the isentrope, de = p/rho^2 drho.
    const Gruneisen full{2,Real(1.2),Real(0.1),Real(0.05),Real(1.5),Real(0.2),0};
    for (Real rho : {Real(1.8),Real(2.5),Real(3)}) {
        const Real e = Real(0.7), d = sizeof(Real)==sizeof(float) ? Real(4e-3) : Real(1e-5);
        Real middle=0, high=0, low=0, unused=0;
        gruneisen_pressure(full,2,rho,e,middle,c);
        require(sph::finite(middle),"EOS state");
        const Real de = middle/(rho*rho)*d;
        gruneisen_pressure(full,2,rho+d,e+de,high,unused);
        gruneisen_pressure(full,2,rho-d,e-de,low,unused);
        require(sph::finite(high) && sph::finite(low),"EOS neighbors");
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
    L(0,1)=L(1,0)=Real(0.001);
    johnson_cook_update(m,L,1,0,stress,strain,increment);
    require(finite(stress),"elastic update");
    require(strain==0 && increment==0 && close(stress.xy(),Real(0.02)),"elastic predictor");
    L(0,1)=L(1,0)=1;
    stress={};
    johnson_cook_update(m,L,1,0,stress,strain,increment);
    require(finite(stress),"plastic update");
    require(strain>0 && increment==strain,"plastic history");
    require(close(von_mises(stress),jc_flow_stress(m,strain,strain,0),Real(3e-5)),"return residual");

    // Every invalid case has to end with NaN in the stress and no plastic increment.
    auto jc_fails=[&](JohnsonCook law, Mat3 gradient, Real dt, Real energy, Sym3 s, Real eps) {
        Real d=1;
        johnson_cook_update(law,gradient,dt,energy,s,eps,d);
        for (Real v : s.data) if (!invalid(v)) return false;
        return d==0;
    };
    JohnsonCook softening=m, overflow=m;
    softening.B=-100;       // validate() rejects this, it only triggers the check
    overflow.B=max_real;
    require(jc_fails(m,L,1,0,stress,-1) && jc_fails(m,L,1,0,stress,nan_real),"JC invalid plastic strain");
    require(jc_fails(m,L,0,0,stress,0) && jc_fails(m,L,1,nan_real,stress,0),"JC invalid time step or energy");
    require(jc_fails(m,L*nan_real,1,0,stress,0) && jc_fails(m,L*max_real,1,0,stress,0),"JC trial stress");
    require(jc_fails(m,L,1,0,stress*nan_real,0),"JC old stress");
    require(jc_fails(softening,L,1,0,stress,1),"JC negative yield stress");
    require(jc_fails(overflow,L*1000,1,0,stress,0),"JC flow stress");

    JohnsonCookDamage damage_law{};
    damage_law.D1=Real(2.5); damage_law.reference_rate=1; damage_law.thermal=m.thermal;
    Real damage=0;
    johnson_cook_damage_update(damage_law,1,0,0,stress,strain,damage);
    require(close(damage,strain/Real(2.5)),"damage");
    const Real before=damage;
    johnson_cook_damage_update(damage_law,1,0,0,stress,0,damage);
    require(damage==before,"damage without plastic flow");
    damage_law.D1=Real(0.01);
    johnson_cook_damage_update(damage_law,1,0,0,stress,strain,damage);
    require(damage==1,"damage saturates");
    damage=-1;
    johnson_cook_damage_update(damage_law,1,0,0,stress,strain,damage);
    require(invalid(damage),"damage invalid history");
    johnson_cook_damage_update(damage_law,1,0,0,stress,0,damage);
    require(invalid(damage),"damage NaN without plastic flow");
    damage=0; damage_law.D2=1; damage_law.D3=-1;
    johnson_cook_damage_update(damage_law,1,1,0,{},strain,damage);
    require(invalid(damage),"damage triaxiality singularity");
    damage=0;
    johnson_cook_damage_update(damage_law,1,max_real,0,stress,strain,damage);
    require(invalid(damage),"damage fracture strain");

    const SpallCutoff spall{-3};
    unsigned char failed=0;
    p=-2; spall_update(spall,p,failed);
    require(p==-2 && !failed,"tension below the limit");
    p=-4; spall_update(spall,p,failed);
    require(p==0 && failed==failed_spall,"spall state");
    p=1; spall_update(spall,p,failed);
    require(p==1 && failed==failed_spall,"spalled material still carries compression");
    for (unsigned char flag : {0,1}) {
        failed=flag; p=nan_real; spall_update(spall,p,failed);
        require(invalid(p),"spall hides NaN");
    }
    failed=failed_damage; p=-2; spall_update(spall,p,failed);
    require(p==-2,"damage alone must not remove tension");

    // Artificial viscosity: approach only, always heating.
    const Viscosity q{1,2};
    const Vec3 d{1,0,0}, approaching{-1,0,0};
    require(q.pair(d,{1,0,0},1,1,1)==0 && q.pair(d,{0,1,0},1,1,1)==0,"viscosity without approach");
    require(q.pair(d,approaching,1,1,1)>0 && close(q.pair(d,approaching,2,3,1),(3/Real(1.01)+2/(Real(1.01)*Real(1.01)))/2) && dot(approaching,kernel_grad(d,1))>0,"viscous heating");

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
