#include "math/kernel.h"
#include "sph/viscosity.h"
#include "materials/material.h"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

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

// One particle outside the solver, with its state between those of two others
struct Point {
    static constexpr int stride = 3;
    static constexpr Real untouched = -7;

    Mat3 L{};
    Real density=1, energy=-1, pressure=0, sound_speed=0, plastic_increment=0;
    Sym3 deviator{};
    Byte failed=0;
    std::vector<Real> values;

    explicit Point(const Material& m) : values(stride*size_t(m.state_size()+1),untouched) {}

    MaterialPoint point(const Material& m, Real dt) {
        return {L,density,m.density(),dt,energy,pressure,sound_speed,deviator,plastic_increment,failed};
    }
    State state() { return {values.data()+1,stride}; }

    // Only the entries of this particle may change
    bool neighbors_untouched(const Material& m) const {
        for (size_t k=0;k<values.size();++k)
            if ((k%stride!=1 || k/stride>=size_t(m.state_size())) && values[k]!=untouched) return false;
        return true;
    }
};

// A material is a list of models that run one after another
void test_material(const Gruneisen& eos, const JohnsonCook& strength, JohnsonCookDamage damage) {
    damage.D1=Real(2.5); damage.D2=damage.D3=0;
    const SpallCutoff spall{-3};

    const Material fluid=Material(1).add(eos);
    const Material metal=Material(1).add(eos).add(spall).add(strength).add(damage);
    require(fluid.state_size()==0 && metal.state_size()==2,"state size");
    require(metal.state_names()==std::vector<std::string>{"plastic_strain","damage"},"state names");
    require(rejects([&]{ Material(1).add(SpallCutoff{1}); }),"positive tensile limit accepted");
    require(rejects([&]{ Material(0); }),"zero density accepted");
    require(rejects([&]{ Material m(1); for (int k=0;k<=Material::max_models;++k) m.add(eos); }),"too many models accepted");

    // Start values
    const Material warm=Material(2).add(Gruneisen{2,0,0,0,1,0,3});
    Point start(warm);
    start.density=2;
    warm.init(start.point(warm,0),start.state());
    require(start.energy==Real(1.5) && start.pressure==3,"initial energy and pressure");

    // Without a strength model the deviator stays zero
    Mat3 shear{};
    shear(0,1)=shear(1,0)=1;
    Point water(fluid);
    water.L=shear;
    fluid.init(water.point(fluid,0),water.state());
    fluid.update(water.point(fluid,1),water.state());
    require(von_mises(water.deviator)==0 && water.neighbors_untouched(fluid),"material without strength carries shear");

    // The whole list gives the same values as the laws one after another
    Point p(metal);
    p.L=shear;
    metal.init(p.point(metal,0),p.state());
    require(p.energy==0 && p.state()[0]==0 && p.state()[1]==0,"initial state");

    Real pressure=0, c=0, strain=0, increment=0, d=0;
    Byte failed=0;
    Sym3 s{};
    for (int step=0;step<3;++step) {
        p.density=1-Real(0.1)*step;
        metal.update(p.point(metal,1),p.state());

        gruneisen_pressure(eos,1,p.density,0,pressure,c);
        spall_update(spall,pressure,failed);
        johnson_cook_update(strength,shear,1,0,s,strain,increment);
        johnson_cook_damage_update(damage,1,pressure,0,s,increment,d);
        if (d>=1) { failed|=failed_damage; s=Sym3{}; }

        require(p.pressure==pressure && p.sound_speed==c && p.failed==failed,"pressure of the material");
        for (int k=0;k<6;++k) require(p.deviator.data[k]==s.data[k],"deviator of the material");
        require(p.state()[0]==strain && p.state()[1]==d && p.plastic_increment==increment,"state of the material");
        require(p.neighbors_untouched(metal),"state of another particle changed");
        if (failed) break;
    }
    require(strain>0 && d>0,"no plastic flow");
    require(metal.read_state("damage",p.state())==d && metal.read_state("plastic_strain",p.state())==strain &&
        metal.read_state("porosity",p.state())==0,"state by name");

    // A failed particle keeps its plastic strain and carries no shear
    p.failed=failed_spall;
    metal.update(p.point(metal,1),p.state());
    require(von_mises(p.deviator)==0 && p.plastic_increment==0 && p.state()[0]==strain,"failed particle");
}

// Water: pressure from the density, shear stress from the current rate of deformation
void test_fluid() {
    const Real inf=std::numeric_limits<Real>::infinity();
    const TaitEos tait{1480};
    Real p=1, c=0;
    tait_pressure(tait,1000,1000,p,c);
    require(p==0 && c==1480,"Tait reference state");

    // Exact values for gamma = 2: p = rho0 c0^2 / 2 * (ratio^2 - 1), c = c0 sqrt(ratio)
    tait_pressure({3,2},2,Real(4.5),p,c);
    require(close(p,Real(36.5625)) && close(c,Real(4.5)),"Tait compression");
    tait_pressure({3,2},2,Real(0.5),p,c);
    require(close(p,Real(-8.4375)) && close(c,Real(1.5)),"Tait expansion");

    // The sound speed belongs to the slope of the pressure
    Real high=0, low=0, unused=0;
    const Real d=sizeof(Real)==sizeof(float) ? Real(4e-3) : Real(1e-5);
    tait_pressure({2},1,Real(1.1),p,c);
    tait_pressure({2},1,Real(1.1)+d,high,unused);
    tait_pressure({2},1,Real(1.1)-d,low,unused);
    require(p>0 && c>2 && close(c*c,(high-low)/(2*d),Real(2e-3)),"Tait sound speed");

    for (Real rho : {Real(0),Real(-1),inf,nan_real,max_real}) { // the last one overflows
        tait_pressure(tait,1000,rho,p,c);
        require(invalid(p) && invalid(c),"Tait invalid density");
    }

    // Simple shear with rate 3, and the same with a rotation added on top
    const Real mu=2;
    Mat3 shear{}, rotation{}, volume{};
    shear(0,1)=3;
    rotation(0,1)=5; rotation(1,0)=-5;
    volume(0,0)=volume(1,1)=volume(2,2)=4;
    for (const Mat3& L : {shear,shear+rotation}) {
        const Sym3 s=newtonian_stress(mu,L);
        require(s.xy()==mu*3 && s.xx()==0 && s.yy()==0 && s.zz()==0 && s.xz()==0 && s.yz()==0,"simple shear");
    }
    require(von_mises(newtonian_stress(mu,rotation))==0,"rotation causes friction");
    require(von_mises(newtonian_stress(mu,volume))==0,"volume change causes friction");
    for (Real v : newtonian_stress(mu,shear*nan_real).data) require(invalid(v),"NaN velocity gradient");
    for (Real v : newtonian_stress(mu,shear*max_real).data) require(invalid(v),"viscous stress overflow");

    // As a material: the stress vanishes as soon as the fluid stops deforming
    const Material water=Material(1000).add(tait).add(NewtonianViscosity{mu});
    Point point(water);
    point.density=1000;
    water.init(point.point(water,0),point.state());
    require(point.energy==0 && point.pressure==0 && point.sound_speed==1480,"start values of the fluid");
    point.L=shear;
    point.density=1010;
    for (int step=0;step<3;++step) {
        water.update(point.point(water,1),point.state());
        require(point.deviator.xy()==mu*3 && point.pressure>0 && point.plastic_increment==0,"stress of the fluid");
    }
    point.L={};
    water.update(point.point(water,1),point.state());
    require(von_mises(point.deviator)==0,"fluid at rest carries shear");
    point.density=0;
    water.update(point.point(water,1),point.state());
    require(invalid(total_stress(point.pressure,point.deviator).xx()),"invalid density does not reach the stress");

    for (Real v : {Real(0),Real(-1),inf,nan_real}) {
        require(rejects([&]{ Material(1).add(TaitEos{v}); }),"invalid Tait sound speed accepted");
        require(rejects([&]{ Material(1).add(TaitEos{1,v}); }),"invalid Tait exponent accepted");
    }
    for (Real v : {Real(-1),inf,nan_real})
        require(rejects([&]{ Material(1).add(NewtonianViscosity{v}); }),"invalid viscosity accepted");
    Material(1).add(NewtonianViscosity{0});
}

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

    test_material(eos,m,damage_law);
    test_fluid();

    std::cout << "PASS: EOS, sound speed, strength, damage, spall, viscosity, fluid, material as a list of models\n";
    return 0;
} catch(const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
