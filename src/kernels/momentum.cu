#include "kernels/kernels.hpp"
#include "core/smoothing_kernel.hpp"
#include "core/stress_force.hpp"

namespace sph {

// Starts the accumulation: overwrites acceleration and clears energy_rate.
// Further pair interactions (viscosity) add to both before update_velocity.
__global__ void compute_momentum_kernel(
    int n, const Vec3* position, const Real* mass, const Real* density,
    const Mat3* weighted, const Offset* offsets, const int* neighbors,
    const Vec3* gradients, Real h,
    Vec3* acceleration, Real* energy_rate, const int* step_active, FailureView failure) {
    int i = int(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n || !*step_active) return;

    if (!finite(position[i]) || !finite(density[i]) || density[i] <= 0) {
        acceleration[i] = Vec3{};
        energy_rate[i] = 0;
        capture_failure(failure,i,FailureStage::momentum,
            !finite(position[i]) ? FailureReason::position : FailureReason::density,invalid_state);
        return;
    }

    Vec3 a{};
    const Mat3 own = weighted[i];
    const Vec3 xi = position[i];
    for (Offset e = offsets[i]; e < offsets[i+1]; ++e) {
        int j = neighbors[e];
        Vec3 g = gradients ? gradients[e] : smoothing_kernel_gradient(xi - position[j], h);
        if (g.x == 0 && g.y == 0 && g.z == 0) continue;
        a = a + stress_acceleration(own, weighted[j], g) * mass[j];
    }

    acceleration[i] = a;
    energy_rate[i] = 0;
}

__global__ void update_velocity_kernel(
    int n, Vec3* velocity, const Vec3* acceleration, Real dt, const int* step_active, FailureView failure) {
    int i = int(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n || !*step_active) return;

    const Vec3 next = velocity[i] + acceleration[i] * dt;
    if (!finite(next)) {
        capture_vector_failure(failure,i,FailureStage::momentum,FailureReason::velocity,invalid_state,next);
        return;
    }
    velocity[i] = next;
}

void compute_momentum(Fields& f, Real h, bool cache_gradients) {
    compute_momentum_kernel<<<blocks(int(f.N)), threads>>>(
        int(f.N), f.position.data(), f.mass.data(), f.density.data(),
        f.weighted_stress.data(), f.neighbor_offsets.data(), f.neighbors.data(),
        cache_gradients ? f.kernel_gradients.data() : nullptr, h,
        f.acceleration.data(), f.energy_rate.data(), f.step_active.data(), failure_view(f));
    SPH_CUDA(cudaGetLastError());
}

void update_velocity(Fields& f, Real dt) {
    update_velocity_kernel<<<blocks(int(f.N)), threads>>>(
        int(f.N), f.velocity.data(), f.acceleration.data(), dt, f.step_active.data(), failure_view(f));
    SPH_CUDA(cudaGetLastError());
}

} // namespace sph
