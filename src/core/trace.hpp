#pragma once

#include "materials/johnson_cook.hpp"

namespace sph {

// One record per attempted active step, only allocated in debug mode.
struct TraceRecord {
    uint64_t step{};
    Index particle{}, material{};
    int sorted_index{};
    uint64_t buffered_neighbors{}, active_neighbors{};
    bool correction_enabled{}, correction_fallback{};
    int error_flags{};
    Vec3 x{}, v{};
    Real density_before{}, density_after{}, density_sum{}, density_self{};
    Real energy_before{}, energy_after{};
    Sym3 stress_before{}, stress_after{}, moment{}, correction{};
    Mat3 gradient{}, raw_gradient{};
    JohnsonCookState history_before{}, history_after{};
};

} // namespace sph
