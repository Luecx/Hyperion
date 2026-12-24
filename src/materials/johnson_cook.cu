#include "kernels/kernels.hpp"

namespace sph {

__global__ void update_johnson_cook_kernel(
    int n, const Index* material, Index id, Material m,
    const Mat3* velocity_grad, Real* density, Real* energy, Sym3* stress,
    JohnsonCookState* history, Real dt, const int* step_active, int* error) {
    int i = int(blockIdx.x)*blockDim.x+threadIdx.x;
    if (i>=n || !*step_active || material[i]!=id) return;

    const Mat3 L = velocity_grad[i];
    const Real rho = density[i];
    if (!finite(rho) || rho<=0) { atomicOr(error,invalid_state); return; }

    const Real next_rho = rho*(1-dt*trace(L));
    const Real next_energy = energy[i]+dt*stress_power(stress[i],L)/rho;
    Real pressure = 0;
    if (!gruneisen_pressure(m.eos,m.density,next_rho,next_energy,pressure)) {
        atomicOr(error,invalid_state);
        return;
    }

    JohnsonCookState next = history[i];
    Sym3 s{};
    if (!johnson_cook_update(m.strength,L,dt,pressure,next_energy,stress[i],next,s)) {
        atomicOr(error,invalid_state);
        return;
    }
    if (next.spalled && pressure<0) pressure=0;
    s.xx-=pressure;
    s.yy-=pressure;
    s.zz-=pressure;
    if (!finite(s)) { atomicOr(error,invalid_state); return; }

    density[i]=next_rho;
    energy[i]=next_energy;
    stress[i]=s;
    history[i]=next;
}

void update_johnson_cook(Fields& f, Index id, Material m, Real dt) {
    update_johnson_cook_kernel<<<blocks(int(f.N)),threads>>>(
        int(f.N),f.material.data(),id,m,f.velocity_grad.data(),f.density.data(),f.energy.data(),
        f.stress.data(),f.plastic_history.data(),dt,f.step_active.data(),f.error.data());
    SPH_CUDA(cudaGetLastError());
}

} // namespace sph
