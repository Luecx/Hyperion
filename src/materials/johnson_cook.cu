#include "kernels/kernels.hpp"
#include "core/density.hpp"

namespace sph {

__global__ void update_johnson_cook_kernel(
    int n, const Index* material, Index id, Material m,
    const Mat3* velocity_grad, Real* density, Real* energy, Sym3* stress,
    JohnsonCookState* history, Real dt, const int* step_active, FailureView failure) {
    int i = int(blockIdx.x)*blockDim.x+threadIdx.x;
    if (i>=n || !*step_active || material[i]!=id) return;

    const Mat3 L = velocity_grad[i];
    const Real rho = density[i];
    if (!finite(rho) || rho<=0) {
        capture_failure(failure,i,FailureStage::johnson_cook,FailureReason::density,invalid_state);
        return;
    }

    const Real next_rho = integrate_density(rho,L,dt);
    const Real next_energy = energy[i]+dt*stress_power(stress[i],L)/rho;
    Real pressure = 0;
    FailureReason reason = FailureReason::none;
    if (!gruneisen_pressure(m.eos,m.density,next_rho,next_energy,pressure,&reason)) {
        capture_material_failure(failure,i,FailureStage::johnson_cook,reason,invalid_state,
            next_rho,next_energy,reason == FailureReason::eos_pressure,pressure);
        return;
    }

    JohnsonCookState next = history[i];
    Sym3 s{};
    if (!johnson_cook_update(m.strength,L,dt,pressure,next_energy,stress[i],next,s,&reason)) {
        capture_material_failure(failure,i,FailureStage::johnson_cook,reason,invalid_state,
            next_rho,next_energy,true,pressure);
        return;
    }
    if (next.spalled && pressure<0) pressure=0;
    s.xx-=pressure;
    s.yy-=pressure;
    s.zz-=pressure;
    if (!finite(s)) {
        capture_material_failure(failure,i,FailureStage::johnson_cook,FailureReason::stress,invalid_state,
            next_rho,next_energy,true,pressure,true,s);
        return;
    }

    density[i]=next_rho;
    energy[i]=next_energy;
    stress[i]=s;
    history[i]=next;
}

void update_johnson_cook(Fields& f, Index id, Material m, Real dt) {
    update_johnson_cook_kernel<<<blocks(int(f.N)),threads>>>(
        int(f.N),f.material.data(),id,m,f.velocity_grad.data(),f.density.data(),f.energy.data(),
        f.stress.data(),f.plastic_history.data(),dt,f.step_active.data(),failure_view(f));
    SPH_CUDA(cudaGetLastError());
}

} // namespace sph
