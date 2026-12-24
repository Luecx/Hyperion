#include "kernels/kernels.hpp"
#include "materials/models.hpp"

namespace sph {

__global__ void linear_elastic_kernel(
    int n, const Index* material, const ModelRow<LinearElastic>* table,
    const Mat3* velocity_grad, const Byte* failed, Sym3* deviator, Real* plastic_increment, Real dt, const int* step_active) {
    int i = int(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n || !*step_active) return;
    const auto& row = table[material[i]];
    if (!row.active) return;

    plastic_increment[i] = 0;
    // A nonfinite result is caught when the total stress is assembled.
    deviator[i] = failed[i] ? Sym3{} : deviatoric_trial(deviator[i],velocity_grad[i],row.model.shear,dt);
}

void launch(Fields& f, const ModelRow<LinearElastic>* table, Real dt) {
    linear_elastic_kernel<<<blocks(int(f.N)), threads>>>(
        int(f.N), f.material.data(), table,
        f.velocity_grad.data(), f.failed.data(), f.deviator.data(), f.plastic_increment.data(), dt, f.step_active.data());
    SPH_CUDA(cudaGetLastError());
}

} // namespace sph
