#pragma once

#include "core/fields.hpp"

namespace sph {

// Neighbor list of all particles. The neighbors of particle i are
// indices[offsets[i]] ... indices[offsets[i + 1] - 1].
struct NeighborView {
    const Offset* offsets;
    const int*    indices;
    const Vec3*   gradients;  // cached kernel gradients, null if the cache is off
};

inline NeighborView neighbor_view(Fields& f, bool cache_gradients) {
    return {
        f.neighbor_offsets.data(),
        f.neighbors.data(),
        cache_gradients ? f.kernel_gradients.data() : nullptr,
    };
}

#ifdef __CUDACC__

// Index of the particle handled by the current GPU thread.
__device__ inline int thread_index() {
    return int(blockIdx.x) * blockDim.x + threadIdx.x;
}

#endif

} // namespace sph
