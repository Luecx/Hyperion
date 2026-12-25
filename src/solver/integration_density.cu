#include "solver/integration.h"
#include "sph/density.h"

namespace sph {

// Moves the density of each particle forward by one time step.
//
//   rho_new = rho * exp(-dt * trace(L))
//
// This is the exact solution for a constant velocity gradient L and keeps the
// density positive. Has to run after the energy update, which needs the old
// density, and before the material models, which need the new one.
//
// in:     velocity_grad  velocity gradient L of this step
//         dt             time step
// in/out: density        density of each particle
//
// A strong expansion can round the density to zero. This counts as an error.
__global__ void update_density_kernel(
    const Field<Mat3> velocity_grad,
    const Real        dt,
          Field<Real> density) {

    const int i = thread_index();
    if (i >= int(density.size())) return;

    density.gpu()[i] = integrate_density(density.gpu()[i], velocity_grad.gpu()[i], dt);
}

void update_density(Fields& f, Real dt) {
    const int n = int(f.N);
    constexpr int threads = 256;
    update_density_kernel<<<blocks(n, threads), threads>>>(
        f.velocity_grad, dt, f.density);
    SPH_CUDA(cudaGetLastError());
}

} // namespace sph
