#include "solver/solver.hpp"
#include <fstream>
#include <iomanip>

namespace sph {

namespace {
template<class T>
std::vector<T> download_field(const Field<T>& field) {
    std::vector<T> result(field.size());
    if (!result.empty())
        SPH_CUDA(cudaMemcpy(result.data(), field.data(), result.size() * sizeof(T), cudaMemcpyDeviceToHost));
    return result;
}
}

std::vector<ResultParticle> Solver::download() const {
    synchronize();
    auto x = download_field(fields_.position);
    auto v = download_field(fields_.velocity);
    auto mass = download_field(fields_.mass);
    auto rho = download_field(fields_.density);
    auto energy = download_field(fields_.energy);
    auto stress = download_field(fields_.stress);
    auto id = download_field(fields_.id);
    auto material = download_field(fields_.material);
    auto history = download_field(fields_.plastic_history);
    std::vector<ResultParticle> result(fields_.N);
    for (size_t i = 0; i < result.size(); ++i)
        result[i] = {x[i], v[i], mass[i], rho[i], energy[i], stress[i], id[i], material[i], history[i]};
    return result;
}

void Solver::write_vtk(const std::string& path) const {
    auto particles=download(); std::ofstream out(path);if(!out) throw std::runtime_error("could not open VTK output");
    const char* type=sizeof(Real) == sizeof(double) ? "double" : "float";
    out<<std::setprecision(std::numeric_limits<Real>::max_digits10);
    out<<"# vtk DataFile Version 3.0\nSparseSPH\nASCII\nDATASET POLYDATA\nPOINTS "<<particles.size()<<" "<<type<<'\n';
    for(auto& p:particles) out<<p.x.x<<' '<<p.x.y<<' '<<p.x.z<<'\n';
    out<<"VERTICES "<<particles.size()<<' '<<2*particles.size()<<'\n';for(size_t i=0;i<particles.size();++i) out<<"1 "<<i<<'\n';
    out<<"POINT_DATA "<<particles.size()<<'\n';
    out<<"VECTORS velocity "<<type<<'\n';for(auto& p:particles) out<<p.v.x<<' '<<p.v.y<<' '<<p.v.z<<'\n';
    auto scalar=[&](const char* name,const char* t,auto fn){out<<"SCALARS "<<name<<' '<<t<<" 1\nLOOKUP_TABLE default\n";for(auto& p:particles) out<<fn(p)<<'\n';};
    scalar("density",type,[](auto p){return p.rho;});scalar("mass",type,[](auto p){return p.mass;});scalar("internal_energy",type,[](auto p){return p.energy;});
    scalar("particle_id","unsigned_int",[](auto p){return p.id;});scalar("material_id","unsigned_int",[](auto p){return p.material;});
    scalar("plastic_strain",type,[](auto p){return p.plastic_history.plastic_strain;});
    scalar("damage",type,[](auto p){return p.plastic_history.damage;});
    scalar("spalled","int",[](auto p){return int(p.plastic_history.spalled);});
    out<<"TENSORS stress "<<type<<'\n';for(auto& p:particles) for(int i=0;i<3;++i) out<<p.stress.at(i,0)<<' '<<p.stress.at(i,1)<<' '<<p.stress.at(i,2)<<'\n';
    if(!out) throw std::runtime_error("failed writing VTK");
}
} // namespace sph
