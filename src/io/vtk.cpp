#include "solver/solver.hpp"
#include <fstream>
#include "io/vtk_binary.hpp"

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
    const auto particles = download();
    std::ofstream out(path, std::ios::binary);
    if (!out) throw std::runtime_error("could not open VTK output");
    write_vtk_binary(out, particles);
    out.close();
    if (!out) throw std::runtime_error("failed writing VTK");
}
} // namespace sph
