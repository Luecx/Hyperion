#include "solver/solver.h"
#include <fstream>
#include "io/vtk_binary.h"

namespace sph {

std::vector<ResultParticle> Solver::download() {
    synchronize();

    Fields& f = fields_;
    f.position.sync_cpu();
    f.velocity.sync_cpu();
    f.mass.sync_cpu();
    f.density.sync_cpu();
    f.energy.sync_cpu();
    f.stress.sync_cpu();
    f.id.sync_cpu();
    f.material.sync_cpu();
    f.failed.sync_cpu();
    for (auto& entry : f.states) entry.second.sync_cpu();

    // Null if no material model uses this state
    auto state = [&](const char* name) -> const Real* {
        const auto entry = f.states.find(name);
        return entry == f.states.end() ? nullptr : entry->second.cpu();
    };
    const Real* plastic_strain = state(plastic_strain_state);
    const Real* damage         = state(damage_state);

    std::vector<ResultParticle> result(f.N);
    for (size_t i = 0; i < f.N; ++i)
        result[i] = {f.position.cpu()[i], f.velocity.cpu()[i], f.mass.cpu()[i], f.density.cpu()[i],
                     f.energy.cpu()[i], f.stress.cpu()[i], f.id.cpu()[i], f.material.cpu()[i],
                     read_history(plastic_strain, damage, f.failed.cpu(), int(i))};
    return result;
}

void Solver::write_vtk(const std::string& path) {
    const auto particles = download();
    std::ofstream out(path, std::ios::binary);
    if (!out) throw std::runtime_error("could not open VTK output");

    // States beyond the common history are written under their own name.
    // download() has already copied them to the CPU.
    VtkScalars extra;
    for (const auto& [name, state] : fields_.states)
        if (name != plastic_strain_state && name != damage_state)
            extra.emplace_back(name, std::vector<Real>(state.cpu(), state.cpu() + fields_.N));

    write_vtk_binary(out, particles, extra);
    out.close();
    if (!out) throw std::runtime_error("failed writing VTK");
}

} // namespace sph
