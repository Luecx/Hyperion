#include "materials/models.h"

namespace sph {

__global__ void johnson_cook_kernel(
    int n, const Field<Index> material, const Field<ModelRow<JohnsonCook>> table,
    const Field<Mat3> velocity_grad, const Field<Real> energy, const Field<Byte> failed,
    Field<Sym3> deviator, Field<Real> plastic_strain, Field<Real> plastic_increment, Real dt,
    const Field<int> step_active) {
    const int i = int(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n || !*step_active.gpu()) return;

    const auto& row = table.gpu()[material.gpu()[i]];
    if (!row.active) return;

    // A failed particle carries no shear and does not deform plastically
    if (failed.gpu()[i]) {
        deviator.gpu()[i] = Sym3{};
        plastic_increment.gpu()[i] = 0;
        return;
    }

    johnson_cook_update(row.model, velocity_grad.gpu()[i], dt, energy.gpu()[i],
                        deviator.gpu()[i], plastic_strain.gpu()[i], plastic_increment.gpu()[i]);
}

void launch(Fields& f, const Field<ModelRow<JohnsonCook>>& table, Real dt) {
    const int n = int(f.N);
    johnson_cook_kernel<<<blocks(n), threads>>>(
        n, f.material, table, f.velocity_grad, f.energy, f.failed, f.deviator,
        f.states.at(plastic_strain_state), f.plastic_increment, dt, f.step_active);
    SPH_CUDA(cudaGetLastError());
}

} // namespace sph
