#include "kernels/kernels.hpp"
#include "materials/models.hpp"

namespace sph {

__global__ void linear_eos_kernel(
    int n, const Index* material, const ModelRow<LinearEos>* table,
    const Mat3* velocity_grad, const Real* density, Real* pressure, Real* sound_speed, Real dt, const int* step_active, FailureView failure) {
    int i = int(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n || !*step_active) return;
    const auto& row = table[material[i]];
    if (!row.active) return;

    Real p = pressure[i], c = 0;
    FailureReason reason = FailureReason::none;
    if (!linear_pressure(row.model,velocity_grad[i],dt,density[i],p,c,&reason)) {
        capture_scalar_failure(failure,i,FailureStage::eos,reason,invalid_state,p);
        return;
    }
    pressure[i] = p;
    sound_speed[i] = c;
}

void launch(Fields& f, const ModelRow<LinearEos>* table, Real dt) {
    linear_eos_kernel<<<blocks(int(f.N)), threads>>>(
        int(f.N), f.material.data(), table,
        f.velocity_grad.data(), f.density.data(), f.pressure.data(), f.sound_speed.data(), dt, f.step_active.data(), failure_view(f));
    SPH_CUDA(cudaGetLastError());
}

} // namespace sph
