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
    auto failed = download_field(fields_.failed);
    auto state = [&](const char* name) {
        const auto it = fields_.states.find(name);
        return it == fields_.states.end() ? std::vector<Real>(fields_.N) : download_field(it->second.values);
    };
    auto plastic_strain = state(plastic_strain_state);
    auto damage = state(damage_state);
    std::vector<ResultParticle> result(fields_.N);
    for (size_t i = 0; i < result.size(); ++i)
        result[i] = {x[i], v[i], mass[i], rho[i], energy[i], stress[i], id[i], material[i],
            read_history(plastic_strain.data(), damage.data(), failed.data(), int(i))};
    return result;
}

void Solver::write_vtk(const std::string& path) const {
    const auto particles = download();
    std::ofstream out(path, std::ios::binary);
    if (!out) throw std::runtime_error("could not open VTK output");
    // State of models beyond the common history appears under its own name.
    VtkScalars extra;
    for (const auto& entry : fields_.states)
        if (entry.first != plastic_strain_state && entry.first != damage_state)
            extra.emplace_back(entry.first, download_field(entry.second.values));
    write_vtk_binary(out, particles, extra);
    out.close();
    if (!out) throw std::runtime_error("failed writing VTK");
}
} // namespace sph
