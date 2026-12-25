#include "sph/forces.h"
#include "math/kernel.h"

namespace sph {

// Sums the forces between particle i and all its neighbors j.
//
//   a_i = sum_j m_j * (S_i + S_j - Pi_ij) * grad W_ij
//   q_i = sum_j m_j / 2 * Pi_ij * dot(v_i - v_j, grad W_ij)
//
// S is the weighted stress and Pi the viscosity of the pair. The force of j on
// i is exactly opposite to the force of i on j, so total momentum is conserved.
// The kinetic energy lost to viscosity returns as heat, half to each particle.
//
// in:  position         position of each particle
//      velocity         velocity of each particle
//      mass             mass of each particle
//      density          density of each particle
//      sound_speed      sound speed of each particle
//      weighted_stress  S = stress * B / density^2, see correction.h
//      neighbors        neighbors of each particle
//      viscosity        parameters of the artificial viscosity
//      h                smoothing length, neighbors act up to a distance of 2h
//      step_active      0 if this step is skipped
// out: acceleration     a_i, overwritten
//      energy_rate      q_i, heat per mass and time, overwritten
__global__ void compute_forces_kernel(
    const Field<Vec3>  position,
    const Field<Vec3>  velocity,
    const Field<Real>  mass,
    const Field<Real>  density,
    const Field<Real>  sound_speed,
    const Field<Mat3>  weighted_stress,
    const NeighborList neighbors,
    const Viscosity    viscosity,
    const Real         h,
    const Field<int>   step_active,
          Field<Vec3>  acceleration,
          Field<Real>  energy_rate) {

    const int i = thread_index();
    if (i >= int(position.size()) || !*step_active.gpu()) return;

    const Vec3 xi   = position.gpu()[i];
    const Vec3 vi   = velocity.gpu()[i];
    const Real rhoi = density.gpu()[i];
    const Real ci   = sound_speed.gpu()[i];
    const Mat3 Si   = weighted_stress.gpu()[i];

    Vec3 a{};
    Real q = 0;

    for (const int j : neighbors.of(i)) {
        const Vec3 d = xi - position.gpu()[j];

        // The list also contains particles slightly out of reach
        if (dot(d, d) >= 4 * h * h) continue;

        const Vec3 grad = kernel_grad(d, h);
        const Real mj   = mass.gpu()[j];

        // Stress
        a += mj * ((Si + weighted_stress.gpu()[j]) * grad);

        // Viscosity
        if (viscosity.enabled()) {
            const Vec3 dv    = vi - velocity.gpu()[j];
            const Real rho   = Real(0.5) * (rhoi + density.gpu()[j]);
            const Real c     = Real(0.5) * (ci + sound_speed.gpu()[j]);
            const Real pi_ij = viscosity.pair(d, dv, rho, c, h);

            a -= mj * pi_ij * grad;
            q += Real(0.5) * mj * pi_ij * dot(dv, grad);
        }
    }

    acceleration.gpu()[i] = a;
    energy_rate.gpu()[i]  = q;
}

void compute_forces(
          Fields&       f,
    const NeighborList& neighbors,
    const Viscosity&    viscosity,
          Real          h) {

    compute_forces_kernel<<<blocks(int(f.N)), threads>>>(
        f.position,
        f.velocity,
        f.mass,
        f.density,
        f.sound_speed,
        f.weighted_stress,
        neighbors,
        viscosity,
        h,
        f.step_active,
        f.acceleration,
        f.energy_rate);
    SPH_CUDA(cudaGetLastError());
}

} // namespace sph
