#include "kernels/kernels.hpp"
#include "core/density.hpp"

namespace sph {

__global__ void update_elastic_kernel(
    int n, const Index* material, Index id, ElasticMaterial m, const Mat3* velocity_grad,
    Real* density, Real* energy, Sym3* stress, Real dt, const int* step_active, FailureView failure) {
    int i = int(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n || !*step_active || material[i] != id) return;

    const Mat3 L = velocity_grad[i];
    const Real rho = density[i];
    const Sym3 old = stress[i];
    if (!finite(rho) || rho <= 0) {
        capture_failure(failure,i,FailureStage::elastic,FailureReason::density,invalid_state);
        return;
    }

    const Real next_rho = integrate_density(rho,L,dt);
    const Real next_energy = energy[i] + dt * stress_power(old, L) / rho;
    const Sym3 next_stress = elastic_update(old, L, m.E, m.nu, dt);
    if (!finite(next_rho) || next_rho <= 0 || !finite(next_energy) || !finite(next_stress)) {
        const auto reason = !finite(next_rho) || next_rho <= 0 ? FailureReason::density :
            !finite(next_energy) ? FailureReason::energy : FailureReason::stress;
        capture_material_failure(failure,i,FailureStage::elastic,reason,invalid_state,
            next_rho,next_energy,false,0,true,next_stress);
        return;
    }

    density[i] = next_rho;
    energy[i] = next_energy;
    stress[i] = next_stress;
}

void update_material(Fields& f, Index id, ElasticMaterial m, Real dt) {
    update_elastic_kernel<<<blocks(int(f.N)), threads>>>(
        int(f.N), f.material.data(), id, m, f.velocity_grad.data(),
        f.density.data(), f.energy.data(), f.stress.data(), dt,
        f.step_active.data(), failure_view(f));
    SPH_CUDA(cudaGetLastError());
}

} // namespace sph
