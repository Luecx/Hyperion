#include "solver/integration.h"

namespace sph {

// Moves the velocity of each particle forward by one time step.
//
//   v_new = v + dt * a
//
// in:     acceleration  sum of all accelerations in this step
//         dt            time step
// in/out: velocity      velocity of each particle
__global__ void update_velocity_kernel(
    const Field<Vec3> acceleration,
    const Real        dt,
          Field<Vec3> velocity) {

    const int i = thread_index();
    if (i >= int(velocity.size())) return;

    velocity.gpu()[i] += acceleration.gpu()[i] * dt;
}

void update_velocity(Fields& f, Real dt) {
    const int n = int(f.N);
    constexpr int threads = 256;
    update_velocity_kernel<<<blocks(n, threads), threads>>>(
        f.acceleration, dt, f.velocity);
    SPH_CUDA(cudaGetLastError());
}

} // namespace sph
