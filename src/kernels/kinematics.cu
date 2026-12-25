#include "core/smoothing_kernel.hpp"
#include "kernels/kernels.hpp"
#include "kernels/launch.hpp"

namespace sph {

// Velocity gradient of every particle:
//
//     L_i = [ sum_j  m_j / rho_i * (v_j - v_i) (x) grad W_ij ] * B_i
//
// B_i is the gradient correction from compute_correction.
__global__ void compute_kinematics_kernel(
    int           n,
    NeighborView  neighbors,
    const Vec3*   position,
    const Vec3*   velocity,
    const Real*   mass,
    const Real*   density,
    const Sym3*   correction,
    Mat3*         velocity_grad,
    Real          h,
    const int*    step_active,
    FailureView   failure)
{
    const int i = thread_index();
    if (i >= n || !*step_active) return;

    const Vec3 xi   = position[i];
    const Vec3 vi   = velocity[i];
    const Real rhoi = density[i];

    if (!finite(rhoi) || rhoi <= 0) {
        capture_failure(failure, i, FailureStage::kinematics, FailureReason::density, invalid_state);
        velocity_grad[i] = Mat3{};
        return;
    }

    Mat3 L{};
    for (Offset e = neighbors.offsets[i]; e < neighbors.offsets[i + 1]; ++e) {
        const int  j     = neighbors.indices[e];
        const Vec3 gradW = neighbors.gradients ? neighbors.gradients[e]
                                               : smoothing_kernel_gradient(xi - position[j], h);

        // The list also holds particles just outside the kernel support.
        if (gradW.x == 0 && gradW.y == 0 && gradW.z == 0) continue;

        outer_add(L, velocity[j] - vi, gradW, mass[j] / rhoi);
    }

    velocity_grad[i] = right_multiply_sym(L, correction[i]);
}

void compute_kinematics(Fields& f, Real h, bool cache_gradients) {
    const int n = int(f.N);

    compute_kinematics_kernel<<<blocks(n), threads>>>(
        n,
        neighbor_view(f, cache_gradients),
        f.position.data(),
        f.velocity.data(),
        f.mass.data(),
        f.density.data(),
        f.correction.data(),
        f.velocity_grad.data(),
        h,
        f.step_active.data(),
        failure_view(f));
    SPH_CUDA(cudaGetLastError());
}

} // namespace sph
