#include "materials/models.h"

namespace sph {

__global__ void linear_elastic_kernel(
    int n, const Field<Index> material, const Field<ModelRow<LinearElastic>> table,
    const Field<Mat3> velocity_grad, const Field<Byte> failed, Field<Sym3> deviator,
    Field<Real> plastic_increment, Real dt, const Field<int> step_active) {
    const int i = int(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n || !*step_active.gpu()) return;

    const auto& row = table.gpu()[material.gpu()[i]];
    if (!row.active) return;

    Sym3& s = deviator.gpu()[i];
    s = failed.gpu()[i] ? Sym3{} : deviatoric_trial(s, velocity_grad.gpu()[i], row.model.shear, dt);
    plastic_increment.gpu()[i] = 0;
}

void launch(Fields& f, const Field<ModelRow<LinearElastic>>& table, Real dt) {
    const int n = int(f.N);
    linear_elastic_kernel<<<blocks(n), threads>>>(
        n, f.material, table, f.velocity_grad, f.failed, f.deviator, f.plastic_increment, dt, f.step_active);
    SPH_CUDA(cudaGetLastError());
}

} // namespace sph
