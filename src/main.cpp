#include "solver/solver.hpp"
#include <iostream>
#include <cmath>
#include <string>

int main(int argc,char** argv) try {
    using namespace sph;
    if(argc>2) throw std::invalid_argument("usage: sph_demo [refinement_factor]");
    int refinement=1;
    if(argc==2) {
        std::string arg=argv[1];size_t parsed=0;
        refinement=std::stoi(arg,&parsed);
        if(parsed!=arg.size()||refinement<1||refinement>8)
            throw std::invalid_argument("refinement factor must be 1..8");
    }
    Model model;
    // Dimensionless elastic wave demonstration, not calibrated for impact.
    const Index mat=model.add_material({1,100,Real(0.25)});
    const Real base_dx=Real(0.025), dx=base_dx/refinement;
    const Real h=Real(1.3)*dx, dt=Real(0.00005)/refinement;
    const Real offset=Real(0.5)*(dx-base_dx); // preserve the original particle volume bounds
    for(int z=0;z<6*refinement;++z) for(int y=0;y<6*refinement;++y) for(int x=0;x<40*refinement;++x) {
        Vec3 p{offset+dx*x,offset+dx*y,offset+dx*z};
        Real u=Real(0.01)*std::exp(-Real(200)*(p.x-Real(0.2))*(p.x-Real(0.2)));
        model.add_particle({p,{u,0,0},dx*dx*dx,mat});
    }
    std::cout<<"Refinement factor: "<<refinement<<" | dx="<<dx<<" | particles="<<model.particles().size()<<'\n';
    Solver simulation(model,{h,dt});
    simulation.write_vtk("wave_000.vtk");
    for(int i=1;i<=5;++i) {
        simulation.run(100*refinement); // fixed physical output interval
        simulation.write_vtk("wave_"+std::to_string(i)+".vtk");
    }
    std::cout<<"Wrote elastic wave VTK snapshots for "<<model.particles().size()<<" particles\n";
    return 0;
} catch(const std::exception& e) {std::cerr<<e.what()<<'\n';return 1;}
