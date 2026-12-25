#include "materials/models.h"
#include "math/finite.h"

namespace sph {

__global__ void johnson_cook_damage_kernel(
    int n, const Field<Index> material, const Field<ModelRow<JohnsonCookDamage>> table,
    const Field<Real> pressure, const Field<Real> energy, const Field<Real> plastic_increment,
    Field<Sym3> deviator, Field<Real> damage, Field<Byte> failed, Real dt,
    const Field<int> step_active) {
    const int i = int(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n || !*step_active.gpu()) return;

    const auto& row = table.gpu()[material.gpu()[i]];
    if (!row.active || failed.gpu()[i]) return;

    Real& d = damage.gpu()[i];
    johnson_cook_damage_update(row.model, dt, pressure.gpu()[i], energy.gpu()[i], deviator.gpu()[i],
                               plastic_increment.gpu()[i], d);

    // check_state() does not see the damage, so an invalid one goes into the stress
    if (!finite(d)) {
        deviator.gpu()[i] = deviator.gpu()[i] * nan_real;
    } else if (d >= 1) {
        failed.gpu()[i] |= failed_damage;
        deviator.gpu()[i] = Sym3{};
    }
}

void launch(Fields& f, const Field<ModelRow<JohnsonCookDamage>>& table, Real dt) {
    const int n = int(f.N);
    johnson_cook_damage_kernel<<<blocks(n), threads>>>(
        n, f.material, table, f.pressure, f.energy, f.plastic_increment, f.deviator,
        f.states.at(damage_state), f.failed, dt, f.step_active);
    SPH_CUDA(cudaGetLastError());
}

} // namespace sph
