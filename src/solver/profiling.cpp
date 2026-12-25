#include "solver/solver.h"
#include <iostream>
#include <iomanip>
#include <sstream>

namespace sph {

void Solver::print_header() {
    if (header_written_) return;
    header_written_ = true;

    using std::setw;
    std::cout << "\nSparseSPH | " << fields_.N << " particles | " << materials_.size()
              << " materials | FP" << 8 * sizeof(Real)
              << " | renormalization " << (config_.renormalize ? "REGULARIZED" : "OFF")
              << " | dt=" << config_.dt << " | h=" << config_.h << '\n'
              << "Neighbors: " << (config_.reuse ? "buffered CSR" : "CSR rebuilt every step")
              << " | skin=" << skin_ << '\n'
              << "Material steps: " << pipeline_.description()
              << " | viscosity alpha=" << config_.viscosity.alpha << " beta=" << config_.viscosity.beta << '\n'
              << "Timings [ms]: avg = interval average; stages = last step; rebuild_ms = total setup in interval.\n"
              << setw(10) << "step" << setw(13) << "time" << setw(9) << "cells"
              << setw(10) << "nbrs/pt" << setw(10) << "rebuilds" << setw(13) << "rebuild_ms"
              << setw(11) << "avg GPU" << setw(11) << "avg wall" << setw(11) << "sample"
              << setw(12) << "correction" << setw(11) << "weighted" << setw(11) << "forces"
              << setw(12) << "kinematics" << setw(10) << "material" << setw(13) << "drift/check" << '\n';
}

void Solver::start_interval() {
    interval_steps_      = 0;
    interval_rebuilds_   = 0;
    interval_rebuild_ms_ = 0;
    interval_start_      = std::chrono::steady_clock::now();
    timing_.mark(Profiling::interval_start);
}

// The last step has already waited for the GPU, so all times are available
void Solver::print_report() {
    using P = Profiling;
    const double wall_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - interval_start_).count();

    using std::setw;
    std::ostringstream line;
    line << setw(10) << iteration_ << std::scientific << std::setprecision(5)
         << setw(13) << double(iteration_) * double(config_.dt)
         << setw(9) << grid_.count() << std::fixed << std::setprecision(1)
         << setw(10) << double(neighbors_.count()) / double(fields_.N)
         << setw(10) << interval_rebuilds_ << std::setprecision(3) << setw(13) << interval_rebuild_ms_
         << setw(11) << timing_.elapsed(P::interval_start, P::sample_end) / interval_steps_
         << setw(11) << wall_ms / interval_steps_ << setw(11) << timing_.elapsed(P::sample_start, P::sample_end)
         << setw(12) << timing_.elapsed(P::sample_start, P::correction_end)
         << setw(11) << timing_.elapsed(P::correction_end, P::weighted_end)
         << setw(11) << timing_.elapsed(P::weighted_end, P::forces_end)
         << setw(12) << timing_.elapsed(P::forces_end, P::kinematics_end)
         << setw(10) << timing_.elapsed(P::kinematics_end, P::material_end)
         << setw(13) << timing_.elapsed(P::material_end, P::sample_end);
    std::cout << line.str() << std::endl;
}

} // namespace sph
