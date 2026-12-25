#include "kernels/kernels.hpp"
#include "core/smoothing_kernel.hpp"

namespace sph {

// Adds to acceleration and energy_rate. The pair force is antisymmetric with
// the uncorrected gradient, hence momentum is conserved; the dissipated kinetic
// energy is returned as heat, half to each particle.
__global__ void add_viscosity_kernel(
    int n, const Vec3* position, const Vec3* velocity, const Real* mass,
    const Real* density, const Real* sound_speed, const Offset* offsets, const int* neighbors,
    const Vec3* gradients, Viscosity viscosity, Real h,
    Vec3* acceleration, Real* energy_rate, const int* step_active) {
    int i = int(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n || !*step_active) return;

    Vec3 a{};
    Real heating = 0;
    const Vec3 xi = position[i];
    const Vec3 vi = velocity[i];
    for (Offset e = offsets[i]; e < offsets[i+1]; ++e) {
        const int j = neighbors[e];
        const Vec3 d = xi - position[j];
        const Vec3 g = gradients ? gradients[e] : smoothing_kernel_gradient(d, h);
        if (g.x == 0 && g.y == 0 && g.z == 0) continue;
        const Vec3 dv = vi - velocity[j];
        const Real pi_ij = viscous_pair(viscosity, d, dv, h,
            Real(0.5)*(density[i]+density[j]), Real(0.5)*(sound_speed[i]+sound_speed[j]));
        if (pi_ij == 0) continue;
        a = a - g * (mass[j]*pi_ij);
        heating += Real(0.5)*mass[j]*pi_ij*dot(dv,g);
    }
    // Nonfinite results are caught by the velocity and energy updates.
    acceleration[i] = acceleration[i] + a;
    energy_rate[i] += heating;
}

void add_viscosity(Fields& f, const Viscosity& viscosity, Real h, bool cache_gradients) {
    add_viscosity_kernel<<<blocks(int(f.N)), threads>>>(
        int(f.N), f.position.data(), f.velocity.data(), f.mass.data(), f.density.data(),
        f.sound_speed.data(), f.neighbor_offsets.data(), f.neighbors.data(),
        cache_gradients ? f.kernel_gradients.data() : nullptr, viscosity, h,
        f.acceleration.data(), f.energy_rate.data(), f.step_active.data());
    SPH_CUDA(cudaGetLastError());
}

} // namespace sph
