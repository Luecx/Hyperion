#pragma once

#include "core/field.hpp"
#include <array>

namespace sph {

// CUDA event timing only. No particle fields, allocations or scheduling.
class Profiling {
public:
    enum Stage {
        interval_start,
        rebuild_start, rebuild_end,
        sample_start, correction_end, weighted_end, momentum_end,
        kinematics_end, material_end, sample_end,
        stage_count
    };
private:
    std::array<cudaEvent_t, stage_count> events_{};

public:
    Profiling() {
        try {
            for (auto& event : events_) SPH_CUDA(cudaEventCreate(&event));
        } catch (...) {
            for (auto event : events_) if (event) cudaEventDestroy(event);
            throw;
        }
    }

    ~Profiling() { for (auto event : events_) cudaEventDestroy(event); }
    Profiling(const Profiling&) = delete;
    Profiling& operator=(const Profiling&) = delete;

    void mark(Stage stage) { SPH_CUDA(cudaEventRecord(events_[stage], 0)); }

    float elapsed(Stage start, Stage end) const {
        float ms = 0;
        SPH_CUDA(cudaEventElapsedTime(&ms, events_[start], events_[end]));
        return ms;
    }
};

} // namespace sph
