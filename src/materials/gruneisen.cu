#include "kernels/kernels.hpp"
#include "materials/models.hpp"

namespace sph {

__global__ void gruneisen_kernel(
    int n, const Index* material, const ModelRow<Gruneisen>* table,
    const Real* density, const Real* energy, Real* pressure, Real* sound_speed, const int* step_active, FailureView failure) {
    int i = int(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n || !*step_active) return;
    const auto& row = table[material[i]];
    if (!row.active) return;

    Real p = 0, c = 0;
    FailureReason reason = FailureReason::none;
    if (!gruneisen_pressure(row.model,row.density,density[i],energy[i],p,c,&reason)) {
        capture_scalar_failure(failure,i,FailureStage::eos,reason,invalid_state,p);
        return;
    }
    pressure[i] = p;
    sound_speed[i] = c;
}

void launch(Fields& f, const ModelRow<Gruneisen>* table, Real) {
    gruneisen_kernel<<<blocks(int(f.N)), threads>>>(
        int(f.N), f.material.data(), table,
        f.density.data(), f.energy.data(), f.pressure.data(), f.sound_speed.data(), f.step_active.data(), failure_view(f));
    SPH_CUDA(cudaGetLastError());
}

} // namespace sph
