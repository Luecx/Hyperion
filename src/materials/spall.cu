#include "kernels/kernels.hpp"
#include "materials/models.hpp"

namespace sph {

__global__ void spall_kernel(
    int n, const Index* material, const ModelRow<SpallCutoff>* table,
    Real* pressure, Byte* failed, const int* step_active) {
    int i = int(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n || !*step_active) return;
    const auto& row = table[material[i]];
    if (!row.active) return;

    spall_update(row.model,pressure[i],failed[i]);
}

void launch(Fields& f, const ModelRow<SpallCutoff>* table, Real) {
    spall_kernel<<<blocks(int(f.N)), threads>>>(
        int(f.N), f.material.data(), table,
        f.pressure.data(), f.failed.data(), f.step_active.data());
    SPH_CUDA(cudaGetLastError());
}

} // namespace sph
