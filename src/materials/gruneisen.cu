#include "materials/models.h"

namespace sph {

__global__ void gruneisen_kernel(
    int n, const Field<Index> material, const Field<ModelRow<Gruneisen>> table,
    const Field<Real> density, const Field<Real> energy, Field<Real> pressure, Field<Real> sound_speed) {
    const int i = int(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;

    const auto& row = table.gpu()[material.gpu()[i]];
    if (!row.active) return;

    gruneisen_pressure(row.model, row.density, density.gpu()[i], energy.gpu()[i],
                       pressure.gpu()[i], sound_speed.gpu()[i]);
}

void launch(Fields& f, const Field<ModelRow<Gruneisen>>& table, Real) {
    const int n = int(f.N);
    constexpr int threads = 256;
    gruneisen_kernel<<<blocks(n, threads), threads>>>(
        n, f.material, table, f.density, f.energy, f.pressure, f.sound_speed);
    SPH_CUDA(cudaGetLastError());
}

} // namespace sph
