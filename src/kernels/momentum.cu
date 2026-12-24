#include "kernels/kernels.hpp"
#include "core/correction.hpp"

namespace sph {

__global__ void update_momentum_kernel(
    int n, const Vec3* position, Vec3* velocity, const Real* mass, const Real* density,
    const Mat3* weighted, const Offset* offsets, const int* neighbors,
    const Vec3* gradients, Real h, Real dt, const int* step_active, FailureView failure) {
    int i = int(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n || !*step_active) return;

    if (!finite(position[i]) || !finite(density[i]) || density[i] <= 0) {
        capture_failure(failure,i,FailureStage::momentum,
            !finite(position[i]) ? FailureReason::position : FailureReason::density,invalid_state);
        return;
    }

    Vec3 a{};
    const Mat3 own = weighted[i];
    const Vec3 xi = position[i];
    for (Offset e = offsets[i]; e < offsets[i+1]; ++e) {
        int j = neighbors[e];
        Vec3 g = gradients ? gradients[e] : grad_kernel(xi - position[j], h);
        if (g.x == 0 && g.y == 0 && g.z == 0) continue;
        a = a + pair_matvec(own, weighted[j], g) * mass[j];
    }

    Vec3 next = velocity[i] + a * dt;
    if (!finite(next)) {
        capture_vector_failure(failure,i,FailureStage::momentum,FailureReason::velocity,invalid_state,next);
        return;
    }
    velocity[i] = next;
}

void update_momentum(Fields& f, Real h, Real dt, bool cache_gradients) {
    update_momentum_kernel<<<blocks(int(f.N)), threads>>>(
        int(f.N), f.position.data(), f.velocity.data(), f.mass.data(), f.density.data(),
        f.weighted_stress.data(), f.neighbor_offsets.data(), f.neighbors.data(),
        cache_gradients ? f.kernel_gradients.data() : nullptr, h, dt,
        f.step_active.data(), failure_view(f));
    SPH_CUDA(cudaGetLastError());
}

} // namespace sph
