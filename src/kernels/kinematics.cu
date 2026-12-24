#include "kernels/kernels.hpp"
#include "core/correction.hpp"

namespace sph {

__global__ void compute_kinematics_kernel(
    int n, const Vec3* position, const Vec3* velocity, const Real* mass, const Real* density,
    const Sym3* correction, Mat3* velocity_grad, const Offset* offsets,
    const int* neighbors, const Vec3* gradients, Real h, const int* step_active, FailureView failure) {
    int i = int(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n || !*step_active) return;

    if (!finite(density[i]) || density[i] <= 0) {
        capture_failure(failure,i,FailureStage::kinematics,FailureReason::density,invalid_state);
        velocity_grad[i] = Mat3{};
        return;
    }

    Mat3 L{};
    const Vec3 xi = position[i];
    const Vec3 vi = velocity[i];
    for (Offset e = offsets[i]; e < offsets[i+1]; ++e) {
        int j = neighbors[e];
        Vec3 g = gradients ? gradients[e] : grad_kernel(xi - position[j], h);
        if (g.x == 0 && g.y == 0 && g.z == 0) continue;
        outer_add(L, velocity[j] - vi, g, mass[j] / density[i]);
    }
    velocity_grad[i] = right_multiply_sym(L, correction[i]);
}

void compute_kinematics(Fields& f, Real h, bool cache_gradients) {
    compute_kinematics_kernel<<<blocks(int(f.N)), threads>>>(
        int(f.N), f.position.data(), f.velocity.data(), f.mass.data(), f.density.data(),
        f.correction.data(), f.velocity_grad.data(), f.neighbor_offsets.data(), f.neighbors.data(),
        cache_gradients ? f.kernel_gradients.data() : nullptr, h, f.step_active.data(), failure_view(f));
    SPH_CUDA(cudaGetLastError());
}

} // namespace sph
