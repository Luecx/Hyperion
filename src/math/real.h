#pragma once
#include <limits>

namespace sph {
#ifdef SPH_DOUBLE
    using Real = double;
#else
    using Real = float;
#endif

constexpr Real pi       = Real(3.14159265358979323846);
constexpr Real max_real = std::numeric_limits<Real>::max();

// Marks a result as invalid. Every calculation with it gives NaN again, so the
// error reaches the particle state, where check_state() finds it.
constexpr Real nan_real = std::numeric_limits<Real>::quiet_NaN();

} // namespace sph