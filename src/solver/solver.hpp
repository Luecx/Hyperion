#pragma once

#include "model.hpp"
#include "core/fields.hpp"
#include "core/viscosity.hpp"
#include "materials/pipeline.hpp"
#include "solver/profiling.hpp"
#include <string>
#include <fstream>

namespace sph {

struct Config {
    Real h;
    Real dt;
    Vec3 grid_origin{};
    Viscosity viscosity{};
};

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
    const bool reuse_;
    const bool cache_gradients_;
    const bool renormalize_;
    const Real skin_;
    const Real search_radius_;
    const int dispatch_limit_;
    const int log_every_;

    bool rebuild_required_ = true;
    bool header_written_ = false;
    uint64_t iteration_ = 0;
    Profiling timing_;
    const int trace_particle_;
    std::ofstream trace_file_;
    std::vector<TraceRecord> trace_host_;

    // Numerical algorithm
    void rebuild_neighbors();
    void iteration(bool profile);

    // Dispatch, validation and monitoring
    void execute(int steps, bool report);
    void check_errors(bool sync = true) const;
    void flush_trace(int accepted);
    void print_header() const;
    void print_report(int steps, double wall_ms, int rebuilds, float rebuild_ms) const;

public:
    Solver(const Model& model, Config config);
    ~Solver();
    Solver(const Solver&) = delete;
    Solver& operator=(const Solver&) = delete;

    void step();
    void run(int steps);
    void synchronize() const;
    std::vector<ResultParticle> download() const;
    void write_vtk(const std::string& path) const;
};

// Keep the former public class name usable without an extra wrapper object.
using Simulation = Solver;

} // namespace sph
