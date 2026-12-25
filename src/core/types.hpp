#pragma once

#include <cstdint>
#include <limits>

// SPH_HD marks a function that is compiled for the CPU (host) and the GPU (device).
// Without CUDA it expands to nothing, so the same code also runs in the CPU tests.
#ifdef __CUDACC__
#define SPH_HD __host__ __device__
#else
#define SPH_HD
#endif

namespace sph {

#ifdef SPH_DOUBLE
using Real = double;
#else
using Real = float;
#endif

using Index = uint32_t;  // particle and material IDs

constexpr Real pi       = Real(3.14159265358979323846);
constexpr Real max_real = std::numeric_limits<Real>::max();

} // namespace sph
