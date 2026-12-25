#include "solver/integration.h"

namespace sph {

// Moves the specific internal energy of each particle forward by one time step.
//
//   e_new = e + dt * ((stress : L) / rho + energy_rate)
//
// Has to run before the density update and the material models, because it needs
// the density and stress from before this step.
//
// in:     stress         total stress from before this step
//         velocity_grad  velocity gradient L of this step
//         density        density rho from before this step
//         energy_rate    heating per mass from the artificial viscosity
//         dt             time step
//         step_active    0 if the neighbor list is outdated, then nothing is done
// in/out: energy         internal energy per mass
__global__ void update_energy_kernel(
    const Field<Sym3> stress,
    const Field<Mat3> velocity_grad,
    const Field<Real> density,
    const Field<Real> energy_rate,
    const Real        dt,
    const Field<int>  step_active,
          Field<Real> energy) {

    const int i = thread_index();
    if (i >= int(energy.size()) || !*step_active.gpu()) return;

    // Work done by the stress, per volume and time
    const Real stress_power = ddot(stress.gpu()[i], velocity_grad.gpu()[i]);

    energy.gpu()[i] += dt * (stress_power / density.gpu()[i] + energy_rate.gpu()[i]);
}

void update_energy(Fields& f, Real dt) {
    const int n = int(f.N);
    update_energy_kernel<<<blocks(n), threads>>>(
        f.stress, f.velocity_grad, f.density, f.energy_rate, dt, f.step_active, f.energy);
    SPH_CUDA(cudaGetLastError());
}

} // namespace sph
