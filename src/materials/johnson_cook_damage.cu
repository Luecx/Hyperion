#include "kernels/kernels.hpp"
#include "materials/models.hpp"

namespace sph {

__global__ void johnson_cook_damage_kernel(
    int n, const Index* material, const ModelRow<JohnsonCookDamage>* table,
    const Real* pressure, const Real* energy, const Real* plastic_increment,
    Sym3* deviator, Real* damage, Byte* failed, Real dt, const int* step_active, FailureView failure) {
    int i = int(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n || !*step_active) return;
    const auto& row = table[material[i]];
    if (!row.active) return;

    if (failed[i]) return;
    Real d = damage[i];
    FailureReason reason = FailureReason::none;
    if (!johnson_cook_damage_update(row.model,dt,pressure[i],energy[i],deviator[i],plastic_increment[i],d,&reason)) {
        capture_scalar_failure(failure,i,FailureStage::damage,reason,invalid_state,d);
        return;
    }
    damage[i] = d;
    if (d >= 1) {
        failed[i] |= failed_damage;
        deviator[i] = Sym3{};
    }
}

void launch(Fields& f, const ModelRow<JohnsonCookDamage>* table, Real dt) {
    johnson_cook_damage_kernel<<<blocks(int(f.N)), threads>>>(
        int(f.N), f.material.data(), table,
        f.pressure.data(), f.energy.data(), f.plastic_increment.data(),
        f.deviator.data(), f.state(damage_state), f.failed.data(), dt, f.step_active.data(), failure_view(f));
    SPH_CUDA(cudaGetLastError());
}

} // namespace sph
