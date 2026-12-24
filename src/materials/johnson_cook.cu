#include "kernels/kernels.hpp"
#include "materials/models.hpp"

namespace sph {

__global__ void johnson_cook_kernel(
    int n, const Index* material, const ModelRow<JohnsonCook>* table,
    const Mat3* velocity_grad, const Real* energy, const Byte* failed, Sym3* deviator,
    Real* plastic_strain, Real* plastic_increment, Real dt, const int* step_active, FailureView failure) {
    int i = int(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n || !*step_active) return;
    const auto& row = table[material[i]];
    if (!row.active) return;

    if (failed[i]) {
        deviator[i] = Sym3{};
        plastic_increment[i] = 0;
        return;
    }
    Sym3 s = deviator[i];
    Real strain = plastic_strain[i], increment = 0;
    FailureReason reason = FailureReason::none;
    if (!johnson_cook_update(row.model,velocity_grad[i],dt,energy[i],s,strain,increment,&reason)) {
        capture_stress_failure(failure,i,FailureStage::strength,reason,invalid_state,s);
        return;
    }
    deviator[i] = s;
    plastic_strain[i] = strain;
    plastic_increment[i] = increment;
}

void launch(Fields& f, const ModelRow<JohnsonCook>* table, Real dt) {
    johnson_cook_kernel<<<blocks(int(f.N)), threads>>>(
        int(f.N), f.material.data(), table,
        f.velocity_grad.data(), f.energy.data(), f.failed.data(), f.deviator.data(),
        f.state(plastic_strain_state), f.plastic_increment.data(), dt, f.step_active.data(), failure_view(f));
    SPH_CUDA(cudaGetLastError());
}

} // namespace sph
