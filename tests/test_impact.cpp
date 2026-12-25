// Symmetric aluminium plate impact at 6 km/s against the exact Hugoniot state.
// Units: mm, us, mg, GPa. The centre is read before lateral release arrives.
#include "solver/solver.h"
#include "materials/models.h"
#include <cmath>
#include <iostream>

using namespace sph;

void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

int main() try {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices) {
        std::cout << "SKIP: no CUDA device\n";
        return 77;
    }

    const Real rho0 = Real(2.7), c0 = Real(5.35), s1 = Real(1.34);
    const Real impact = 6, dx = Real(0.1), dt = Real(0.001);
    const Gruneisen eos{c0,s1,0,0,2,0,0};
    JohnsonCook jc{};
    jc.shear=26; jc.A=Real(0.324); jc.B=Real(0.114); jc.n=Real(0.42); jc.C=Real(0.002); jc.m=Real(1.34);
    jc.reference_rate=Real(1e-6); jc.thermal={Real(8.85e-4),925,293};

    Model model;
    const Index metal = model.add_material(Material(rho0).use(eos).use(SpallCutoff{Real(-1.2)}).use(jc));
    const Index fluid = model.add_material(Material(rho0).use(eos)); // no deviatoric part
    const int half = 20, width = 36;
    for (int i=-half; i<half; ++i)
        for (int j=0; j<width; ++j)
            for (int k=0; k<width; ++k)
                model.add_particle({{(i+Real(0.5))*dx,(j-Real(0.5)*(width-1))*dx,(k-Real(0.5)*(width-1))*dx},
                    {i<0 ? impact : Real(0),0,0},rho0*dx*dx*dx,i<0 ? metal : fluid});

    Solver solver(model,{Real(1.3)*dx,dt});
    const int steps = 170;
    solver.run(steps);

    const Real up = impact/2, shock = c0+s1*up;
    const Real exact_pressure = rho0*shock*up, exact_density = rho0*shock/(shock-up);
    const Real interface = up*steps*dt;
    double energy = 0, initial = 0, momentum = 0, initial_momentum = 0, pressure[2]{}, square[2]{}, density = 0;
    int count[2]{};
    for (const auto& q : solver.download()) {
        const Particle& start = model.particles()[q.id];
        energy += q.mass*(0.5*dot(q.v,q.v)+q.energy);
        initial += 0.5*q.mass*dot(start.velocity,start.velocity);
        momentum += q.mass*q.v.x();
        initial_momentum += q.mass*start.velocity.x();
        if (q.material == fluid)
            require(q.stress.xy()==0 && q.stress.xx()==q.stress.yy() && q.history.plastic_strain==0,
                "material without strength carries shear");
        const Real depth = std::abs(start.position.x());
        if (depth<Real(0.35) || depth>Real(0.75) ||
            std::abs(start.position.y())>Real(0.3) || std::abs(start.position.z())>Real(0.3)) continue;
        require((q.x.x()<interface) == (start.position.x()<0),"particles crossed the interface");
        const double p = -(q.stress.xx()+q.stress.yy()+q.stress.zz())/3;
        pressure[q.material] += p;
        square[q.material] += p*p;
        density += q.rho;
        ++count[q.material];
    }
    for (int m=0; m<2; ++m) {
        pressure[m] /= count[m];
        const double spread = std::sqrt(std::max(0.0,square[m]/count[m]-pressure[m]*pressure[m]));
        std::cout << (m==int(metal) ? "Johnson-Cook" : "fluid") << ": p = " << pressure[m] << " +- " << spread
                  << " GPa, exact " << exact_pressure << '\n';
        require(std::abs(pressure[m]/exact_pressure-1)<0.05,"Hugoniot pressure");
        require(spread<0.05*exact_pressure,"oscillation behind the shock");
    }
    density /= count[0]+count[1];
    std::cout << "density " << density << ", exact " << exact_density
              << " | energy ratio " << energy/initial << " | momentum ratio " << momentum/initial_momentum << '\n';
    require(std::abs(density/exact_density-1)<0.03,"Hugoniot density");
    require(std::abs(energy/initial-1)<0.03,"energy balance");
    require(std::abs(momentum/initial_momentum-1)<1e-3,"momentum balance");
    std::cout << "PASS: plate impact\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
