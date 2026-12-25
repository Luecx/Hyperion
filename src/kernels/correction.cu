#include "kernels/kernels.hpp"
#include "core/gradient_correction.hpp"
#include "core/smoothing_kernel.hpp"
#include "core/stress_force.hpp"

namespace sph {

__global__ void compute_correction_kernel(
    int n, const Vec3* position, const Real* mass, const Real* density,
    const Offset* offsets, const int* neighbors, Vec3* gradients, Sym3* correction,
    Real h, bool enabled, const int* rebuild_needed, int* step_active,
    int* accepted_steps, int* correction_errors, FailureView failure) {
    int i = int(blockIdx.x) * blockDim.x + threadIdx.x;

    // GPU-side dispatch gate, fused into the first kernel.
    // The following kernels read step_active after this kernel completes.
    if (i == 0) {
        *step_active = !*rebuild_needed;
        if (*step_active) ++*accepted_steps;
    }
    if (i >= n || *rebuild_needed) return;

    Sym3 B = identity_sym();
    bool valid = finite(density[i]) && density[i] > 0;
    if (!valid) capture_failure(failure,i,FailureStage::correction,FailureReason::density,invalid_state);

    if (enabled || gradients) {
        Sym3 M{};
        for (Offset e = offsets[i]; e < offsets[i+1]; ++e) {
            const int j = neighbors[e];
            const Vec3 d = position[i] - position[j];
            const Vec3 g = smoothing_kernel_gradient(d, h);
            if (gradients) gradients[e] = valid ? g : Vec3{};
            if (enabled && valid && (g.x != 0 || g.y != 0 || g.z != 0))
                add_to_moment(M, d, g, mass[j] / density[i]);
        }

        if (enabled && valid && !gradient_correction(M,B)) {
            capture_failure(failure,i,FailureStage::correction,FailureReason::correction_matrix,invalid_state);
            if (correction_errors) atomicAdd(correction_errors,1);
        }
    }

    correction[i] = B;
}

__global__ void compute_weighted_stress_kernel(
    int n, const Sym3* stress, const Sym3* correction, const Real* density,
    Mat3* weighted, const int* step_active, FailureView failure) {
    int i = int(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n || !*step_active) return;
    if (!finite(density[i]) || density[i] <= 0 || !finite(stress[i])) {
        capture_failure(failure,i,FailureStage::weighted_stress,
            !finite(density[i]) || density[i] <= 0 ? FailureReason::density : FailureReason::stress,invalid_state);
        weighted[i] = Mat3{};
        return;
    }
    weighted[i] = weighted_stress(stress[i], correction[i], density[i]);
}

void compute_correction(Fields& f, Real h, bool enabled, bool cache_gradients, bool profile) {
    if (profile) SPH_CUDA(cudaMemsetAsync(f.correction_errors.data(), 0, sizeof(int), 0));
    compute_correction_kernel<<<blocks(int(f.N)), threads>>>(
        int(f.N), f.position.data(), f.mass.data(), f.density.data(),
        f.neighbor_offsets.data(), f.neighbors.data(),
        cache_gradients ? f.kernel_gradients.data() : nullptr, f.correction.data(),
        h, enabled, f.rebuild_needed.data(), f.step_active.data(), f.accepted_steps.data(),
        profile ? f.correction_errors.data() : nullptr, failure_view(f));
    SPH_CUDA(cudaGetLastError());
}

void compute_weighted_stress(Fields& f) {
    compute_weighted_stress_kernel<<<blocks(int(f.N)), threads>>>(
        int(f.N), f.stress.data(), f.correction.data(), f.density.data(),
        f.weighted_stress.data(), f.step_active.data(), failure_view(f));
    SPH_CUDA(cudaGetLastError());
}

} // namespace sph
