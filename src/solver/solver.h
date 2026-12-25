#pragma once

#include "model.h"
#include "cli/config.h"
#include "data/fields.h"
#include "grid/cell_grid.h"
#include "grid/neighbor_list.h"
#include "grid/particle_order.h"
#include "materials/history.h"
#include "materials/pipeline.h"
#include "solver/profiling.h"
#include <string>

namespace sph {

struct ResultParticle {
    Vec3 x, v;
    Real mass, rho, energy;
    Sym3 stress;
    Index id, material;
    History history{};
};

class Solver {
    Config config_;
    std::vector<Material> materials_;
    Fields fields_;
    MaterialPipeline pipeline_;
    const Real skin_;
    const Real search_radius_;
    CellGrid grid_;
    ParticleOrder order_;
    NeighborList neighbors_;
    const int dispatch_limit_;

    bool rebuild_required_ = true;
    bool header_written_ = false;
    uint64_t iteration_ = 0;
    Profiling timing_;

    // Numerical algorithm
    void rebuild_neighbors();
    void iteration(uint64_t step, bool profile);

    // Dispatch, validation and monitoring
    void execute(int steps, bool report);
    void print_header() const;
    void print_report(int steps, double wall_ms, int rebuilds, float rebuild_ms);

public:
    Solver(const Model& model, Config config);
    ~Solver();
    Solver(const Solver&) = delete;
    Solver& operator=(const Solver&) = delete;

    void step();
    void run(int steps);
    void synchronize();
    std::vector<ResultParticle> download();
    void write_vtk(const std::string& path);
};

// Keep the former public class name usable without an extra wrapper object.
using Simulation = Solver;

} // namespace sph
