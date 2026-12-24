#include "solver/solver.hpp"
#include "core/failure_report.hpp"
#include <chrono>
#include <algorithm>

namespace sph {

void Solver::check_errors() const {
    SPH_CUDA(cudaDeviceSynchronize());
    int flags = 0;
    SPH_CUDA(cudaMemcpy(&flags, fields_.error.data(), sizeof(int), cudaMemcpyDeviceToHost));
    if (flags & (invalid_state | invalid_coordinate)) {
        FailureRecord record{};
        SPH_CUDA(cudaMemcpy(&record,fields_.first_failure.data(),sizeof(record),cudaMemcpyDeviceToHost));
        if (record.stage != 0) throw std::runtime_error(format_failure(record,config_.dt));
    }
    if (flags & invalid_coordinate) throw std::runtime_error("Morton coordinate range exceeded");
    if (flags & invalid_state) throw std::runtime_error("nonfinite or nonpositive physical state");
    if (flags & neighbor_mismatch) throw std::runtime_error("Verlet count/fill mismatch");
}

void Solver::execute(int steps, bool report) {
    using P = Profiling;
    const bool logging = report && log_every_ > 0;
    if (logging && !header_written_) {
        print_header();
        header_written_ = true;
    }

    for (int done = 0; done < steps;) {
        const int interval = std::min(logging ? log_every_ : dispatch_limit_, steps - done);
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
                check_errors();
                if (logging)
                    rebuild_ms += timing_.elapsed(P::rebuild_start, P::rebuild_end);
                ++rebuilds;
            }

            // Enqueue a batch without waiting between individual steps.
            // If drift exhausts the skin, the next iteration becomes a no-op
            // on the device. Retry only the unaccepted iterations after rebuild.
            SPH_CUDA(cudaMemsetAsync(fields_.accepted_steps.data(), 0, sizeof(int), 0));
            const int dispatch = std::min(dispatch_limit_, remaining);
            for (int j = 0; j < dispatch; ++j) {
                // Skipped dispatches are a suffix: every active launch before
                // invalidation corresponds to this physical step number.
                fields_.attempted_step = iteration_ + uint64_t(j) + 1;
                iteration(logging && dispatch == remaining && j + 1 == dispatch);
            }

            check_errors();
            int accepted = 0, stale = 0;
            SPH_CUDA(cudaMemcpy(&accepted, fields_.accepted_steps.data(), sizeof(int), cudaMemcpyDeviceToHost));
            SPH_CUDA(cudaMemcpy(&stale, fields_.rebuild_needed.data(), sizeof(int), cudaMemcpyDeviceToHost));
            if (accepted <= 0 || accepted > dispatch || (accepted < dispatch && !stale))
                throw std::runtime_error("neighbor-list step accounting failed");

            iteration_ += uint64_t(accepted);
            remaining -= accepted;
            rebuild_required_ = !reuse_ || stale != 0;
        }

        // At this point the last profiled step is an accepted physical step.
        const double wall_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - start).count();
        if (logging) print_report(interval, wall_ms, rebuilds, rebuild_ms);
        done += interval;
    }

    if (steps == 0) check_errors();
}

void Solver::step() { execute(1, false); }

void Solver::run(int steps) {
    if (steps < 0) throw std::invalid_argument("negative step count");
    execute(steps, true);
}

void Solver::synchronize() const { check_errors(); }

} // namespace sph
