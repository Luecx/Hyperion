#include "kernels/kernels.hpp"
#include "core/density.hpp"
#include "core/stress_force.hpp"
#include "materials/deviator.hpp"

namespace sph {

__global__ void update_energy_kernel(
    int n, const Sym3* stress, const Mat3* velocity_grad, const Real* density,
    const Real* energy_rate, Real* energy, Real dt, const int* step_active, FailureView failure) {
    int i = int(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n || !*step_active) return;

    if (!finite(density[i]) || density[i] <= 0) {
        capture_failure(failure,i,FailureStage::energy,FailureReason::density,invalid_state);
        return;
    }
    const Real next = energy[i] + dt*(stress_power(stress[i],velocity_grad[i])/density[i] + energy_rate[i]);
    if (!finite(next)) {
        capture_scalar_failure(failure,i,FailureStage::energy,FailureReason::energy,invalid_state,next);
        return;
    }
    energy[i] = next;
}

__global__ void update_density_kernel(
    int n, const Mat3* velocity_grad, Real* density, Real dt, const int* step_active, FailureView failure) {
    int i = int(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n || !*step_active) return;

    const Real next = integrate_density(density[i],velocity_grad[i],dt);
    if (!finite(next) || next <= 0) {
        capture_scalar_failure(failure,i,FailureStage::density,FailureReason::density,invalid_state,next);
        return;
    }
    density[i] = next;
}

__global__ void assemble_stress_kernel(
    int n, const Real* pressure, const Sym3* deviator, Sym3* stress,
    const int* step_active, FailureView failure) {
    int i = int(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n || !*step_active) return;

    const Sym3 next = total_stress(pressure[i],deviator[i]);
    if (!finite(next)) {
        capture_stress_failure(failure,i,FailureStage::stress,FailureReason::stress,invalid_state,next);
        return;
    }
    stress[i] = next;
}

void update_energy(Fields& f, Real dt) {
    update_energy_kernel<<<blocks(int(f.N)), threads>>>(
        int(f.N), f.stress.data(), f.velocity_grad.data(), f.density.data(), f.energy_rate.data(),
        f.energy.data(), dt, f.step_active.data(), failure_view(f));
    SPH_CUDA(cudaGetLastError());
}

void update_density(Fields& f, Real dt) {
    update_density_kernel<<<blocks(int(f.N)), threads>>>(
        int(f.N), f.velocity_grad.data(), f.density.data(), dt, f.step_active.data(), failure_view(f));
    SPH_CUDA(cudaGetLastError());
}

void assemble_stress(Fields& f) {
    assemble_stress_kernel<<<blocks(int(f.N)), threads>>>(
        int(f.N), f.pressure.data(), f.deviator.data(), f.stress.data(),
        f.step_active.data(), failure_view(f));
    SPH_CUDA(cudaGetLastError());
}

} // namespace sph
