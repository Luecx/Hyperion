#include "materials/models.h"

namespace sph {

__global__ void spall_kernel(
    int n, const Field<Index> material, const Field<ModelRow<SpallCutoff>> table,
    Field<Real> pressure, Field<Byte> failed, const Field<int> step_active) {
    const int i = int(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n || !*step_active.gpu()) return;

    const auto& row = table.gpu()[material.gpu()[i]];
    if (!row.active) return;

    spall_update(row.model, pressure.gpu()[i], failed.gpu()[i]);
}

void launch(Fields& f, const Field<ModelRow<SpallCutoff>>& table, Real) {
    const int n = int(f.N);
    spall_kernel<<<blocks(n), threads>>>(n, f.material, table, f.pressure, f.failed, f.step_active);
    SPH_CUDA(cudaGetLastError());
}

} // namespace sph
