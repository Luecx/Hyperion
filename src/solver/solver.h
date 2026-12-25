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
#include <chrono>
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

    uint64_t iteration_ = 0; // number of completed steps

    // Only for the table
    Profiling timing_;
    bool header_written_ = false;
    std::chrono::steady_clock::time_point interval_start_{};
    int interval_steps_ = 0;
    int interval_rebuilds_ = 0;
    float interval_rebuild_ms_ = 0;

    // Numerical algorithm
    void rebuild_neighbors();
    void iteration();

    // Table on the console, one line per interval
    void print_header();
    void start_interval();
    void print_report();

public:
    Solver(const Model& model, Config config);
    ~Solver();
    Solver(const Solver&) = delete;
    Solver& operator=(const Solver&) = delete;

    // One time step. Throws if it leads to an invalid state.
    void step();

    // Several time steps, prints the table
    void run(int steps);

    // Waits for the GPU and throws if there has been an error
    void synchronize();

    std::vector<ResultParticle> download();
    void write_vtk(const std::string& path);
};

// Keep the former public class name usable without an extra wrapper object.
using Simulation = Solver;

} // namespace sph
