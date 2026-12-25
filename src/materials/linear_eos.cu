#include "materials/models.h"

namespace sph {

__global__ void linear_eos_kernel(
    int n, const Field<Index> material, const Field<ModelRow<LinearEos>> table,
    const Field<Mat3> velocity_grad, const Field<Real> density, Field<Real> pressure, Field<Real> sound_speed,
    Real dt, const Field<int> step_active) {
    const int i = int(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n || !*step_active.gpu()) return;

    const auto& row = table.gpu()[material.gpu()[i]];
    if (!row.active) return;

    linear_pressure(row.model, velocity_grad.gpu()[i], dt, density.gpu()[i],
                    pressure.gpu()[i], sound_speed.gpu()[i]);
}

void launch(Fields& f, const Field<ModelRow<LinearEos>>& table, Real dt) {
    const int n = int(f.N);
    linear_eos_kernel<<<blocks(n), threads>>>(
        n, f.material, table, f.velocity_grad, f.density, f.pressure, f.sound_speed, dt,
        f.step_active);
    SPH_CUDA(cudaGetLastError());
}

} // namespace sph
