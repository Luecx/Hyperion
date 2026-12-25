#include "materials/models.h"

namespace sph {

__global__ void spall_kernel(
    int n, const Field<Index> material, const Field<ModelRow<SpallCutoff>> table,
    Field<Real> pressure, Field<Byte> failed) {
    const int i = int(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;

    const auto& row = table.gpu()[material.gpu()[i]];
    if (!row.active) return;

    spall_update(row.model, pressure.gpu()[i], failed.gpu()[i]);
}

void launch(Fields& f, const Field<ModelRow<SpallCutoff>>& table, Real) {
    const int n = int(f.N);
    constexpr int threads = 256;
    spall_kernel<<<blocks(n, threads), threads>>>(n, f.material, table, f.pressure, f.failed);
    SPH_CUDA(cudaGetLastError());
}

} // namespace sph
