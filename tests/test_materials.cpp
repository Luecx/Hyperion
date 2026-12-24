#include "materials/gruneisen.hpp"
#include "materials/johnson_cook.hpp"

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

int main() try {
    Gruneisen eos{2,Real(1.2),0,0,Real(1.5),Real(0.2),0};
    Real p = 0;
    require(gruneisen_pressure(eos,1,1,0,p) && p==0,"reference EOS pressure");
    require(gruneisen_pressure(eos,1,Real(0.9),0,p) && close(p,Real(-0.4)),"EOS expansion");
    require(gruneisen_pressure(eos,1,1,2,p) && close(p,3),"EOS energy");
    require(gruneisen_pressure(eos,1,Real(1.1),0,p) && close(p,Real(0.4096/0.9604)),"EOS compression");
    FailureReason reason=FailureReason::none;
    require(!gruneisen_pressure(eos,1,0,0,p,&reason) && reason==FailureReason::density,"EOS invalid density");
    require(!gruneisen_pressure(eos,1,100,0,p,&reason) && reason==FailureReason::eos_compression_pole,"EOS compression pole");

    JohnsonCook m{};
    m.shear=10; m.A=1; m.B=2; m.n=Real(0.5); m.C=Real(0.02); m.m=1;
    m.melt_temperature=1000; m.reference_temperature=300;
    m.reference_rate=1; m.heat_capacity=2; m.tensile_pressure=-3;
    m.D1=Real(2.5);

    require(close(jc_flow_stress(m,0,0,0),1),"JC static yield");
    require(jc_flow_stress(m,Real(0.1),10,0)>jc_flow_stress(m,Real(0.1),1,0),"JC rate");
    require(jc_flow_stress(m,Real(0.1),1,1)==0,"JC melt");
    JohnsonCookState state{};
    Sym3 stress{};
    Mat3 L{};
    L.a[0][1]=L.a[1][0]=Real(0.001);
    require(johnson_cook_update(m,L,1,0,0,{},state,stress),"elastic update");
    require(state.plastic_strain==0 && close(stress.xy,Real(0.02)),"elastic predictor");
    L.a[0][1]=L.a[1][0]=1;
    require(johnson_cook_update(m,L,1,0,0,{},state,stress),"plastic update");
    require(state.plastic_strain>0 && state.damage>0,"plastic history");
    require(state.damage<1,"plastic return must precede failure");
    require(close(von_mises(stress),jc_flow_stress(m,state.plastic_strain,state.plastic_strain,0),Real(3e-5)),"return residual");

    JohnsonCook failed_material=m;
    failed_material.D1=Real(0.01);
    JohnsonCookState failed{};
    require(johnson_cook_update(failed_material,L,1,0,0,{},failed,stress)
        && failed.damage==1 && von_mises(stress)==0,"damage failure");
    require(johnson_cook_update(failed_material,L,1,0,0,{},failed,stress)
        && failed.damage==1 && von_mises(stress)==0,"damage persists");

    JohnsonCookState invalid{};
    invalid.plastic_strain=-1;
    require(!johnson_cook_update(m,L,1,0,0,{},invalid,stress,&reason) &&
        reason==FailureReason::jc_input,"JC invalid history reason");

    JohnsonCookState spall{};
    require(johnson_cook_update(m,L,1,-4,0,{},spall,stress) && spall.spalled && von_mises(stress)==0,"spall state");
    require(johnson_cook_update(m,L,1,1,0,{},spall,stress) && von_mises(stress)==0,"spall persists");

    std::cout << "PASS: Gruneisen pressure, Johnson-Cook flow, return and history\n";
    return 0;
} catch(const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
