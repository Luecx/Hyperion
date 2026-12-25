#include "solver/solver.h"
#include "io/vtk_binary.h"
#include <algorithm>
#include <fstream>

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
    f.material_state.sync_cpu();

    std::vector<ResultParticle> result(f.N);
    for (size_t i = 0; i < f.N; ++i) {
        const Material& m     = materials_.cpu()[f.material.cpu()[i]];
        const State     state = {f.material_state.cpu() + i, int(f.N)};

        const History history = {m.read_state("plastic_strain", state),
                                 m.read_state("damage", state),
                                 (f.failed.cpu()[i] & failed_spall) != 0};
        result[i] = {f.position.cpu()[i], f.velocity.cpu()[i], f.mass.cpu()[i], f.density.cpu()[i],
                     f.energy.cpu()[i], f.stress.cpu()[i], f.id.cpu()[i], f.material.cpu()[i], history};
    }
    return result;
}

void Solver::write_vtk(const std::string& path) {
    const auto particles = download();
    std::ofstream out(path, std::ios::binary);
    if (!out) throw std::runtime_error("could not open VTK output");

    // Values beyond the common history are written under their own name.
    // download() has already copied them to the CPU.
    VtkScalars extra;
    for (size_t m = 0; m < materials_.size(); ++m)
        for (const std::string& name : materials_.cpu()[m].state_names()) {
            const auto same = [&](const auto& entry) { return entry.first == name; };
            if (name == "plastic_strain" || name == "damage" || std::any_of(extra.begin(), extra.end(), same)) continue;

            std::vector<Real> values;
            for (size_t i = 0; i < fields_.N; ++i) {
                const State state = {fields_.material_state.cpu() + i, int(fields_.N)};
                values.push_back(materials_.cpu()[particles[i].material].read_state(name, state));
            }
            extra.emplace_back(name, std::move(values));
        }

    write_vtk_binary(out, particles, extra);
    out.close();
    if (!out) throw std::runtime_error("failed writing VTK");
}

} // namespace sph
