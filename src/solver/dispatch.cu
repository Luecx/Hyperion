#include "solver/solver.h"
#include "solver/check_state.h"
#include <chrono>
#include <algorithm>
#include <stdexcept>

namespace sph {

void Solver::execute(int steps, bool report) {
    using P = Profiling;
    const bool logging = report && config_.log_every > 0;
    if (logging && !header_written_) {
        print_header();
        header_written_ = true;
    }

    for (int done = 0; done < steps;) {
        const int interval = std::min(logging ? config_.log_every : dispatch_limit_, steps - done);
        int remaining = interval;
        int rebuilds = 0;
        float rebuild_ms = 0;

        const auto start = std::chrono::steady_clock::now();
        if (logging) timing_.mark(P::interval_start);

        while (remaining > 0) {
            if (rebuild_required_) {
                if (logging) timing_.mark(P::rebuild_start);
                rebuild_neighbors();
                if (logging) timing_.mark(P::rebuild_end);
                if (logging) {
                    SPH_CUDA(cudaDeviceSynchronize());
                    rebuild_ms += timing_.elapsed(P::rebuild_start, P::rebuild_end);
                }
                ++rebuilds;
            }

            // Enqueue a batch without waiting between individual steps.
            // If drift exhausts the skin, the next iteration becomes a no-op
            // on the device. Retry only the unaccepted iterations after rebuild.
            SPH_CUDA(cudaMemsetAsync(fields_.accepted_steps.gpu(), 0, sizeof(int), 0));
            const int dispatch = std::min(dispatch_limit_, remaining);
            for (int j = 0; j < dispatch; ++j) {
                // Skipped dispatches are a suffix: every active launch before
                // invalidation corresponds to this physical step number.
                iteration(iteration_ + uint64_t(j) + 1, logging && dispatch == remaining && j + 1 == dispatch);
            }

            SPH_CUDA(cudaDeviceSynchronize());
            throw_on_error(fields_);
            fields_.accepted_steps.sync_cpu();
            fields_.rebuild_needed.sync_cpu();
            const int  accepted = fields_.accepted_steps.cpu()[0];
            const bool stale    = fields_.rebuild_needed.cpu()[0] != 0;
            if (accepted <= 0 || accepted > dispatch || (accepted < dispatch && !stale))
                throw std::runtime_error("neighbor-list step accounting failed");

            iteration_ += uint64_t(accepted);
            remaining -= accepted;
            rebuild_required_ = !config_.reuse || stale;
        }

        // At this point the last profiled step is an accepted physical step.
        const double wall_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - start).count();
        if (logging) print_report(interval, wall_ms, rebuilds, rebuild_ms);
        done += interval;
    }

    if (steps == 0) synchronize();
}

void Solver::step() { execute(1, false); }

void Solver::run(int steps) {
    if (steps < 0) throw std::invalid_argument("negative step count");
    execute(steps, true);
}

void Solver::synchronize() {
    SPH_CUDA(cudaDeviceSynchronize());
    throw_on_error(fields_);
}

} // namespace sph
