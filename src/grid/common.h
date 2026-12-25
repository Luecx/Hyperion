#pragma once
#include <limits.h>
#include <stddef.h>
#include <stdexcept>

namespace sph {

// Checks a particle count. Particles are indexed with int, and one extra
// entry is needed for the end of the last cell or neighbor row.
inline size_t checked_count(size_t n) {
    if (n == 0 || n >= size_t(INT_MAX)) throw std::invalid_argument("particle count must be in [1, INT_MAX - 1]");
    return n;
}

} // namespace sph
