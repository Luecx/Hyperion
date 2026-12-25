#include "solver/integration.h"

namespace sph {

// Moves the velocity of each particle forward by one time step.
//
//   v_new = v + dt * a
//
// Directions with a prescribed velocity get exactly this value instead, no matter
// which forces act on them. This is the only place where the boundary conditions
// are applied during a step. Everything after it already uses the new velocity.
//
// in:     acceleration         sum of all accelerations in this step
//         prescribed_velocity  NaN: the direction is free, otherwise its velocity
//         dt                   time step
// in/out: velocity             velocity of each particle
//
// An invalid velocity in a free direction stays invalid.
__global__ void update_velocity_kernel(
    const Field<Vec3> acceleration,
    const Field<Vec3> prescribed_velocity,
    const Real        dt,
          Field<Vec3> velocity) {

    const int i = thread_index();
    if (i >= int(velocity.size())) return;

    Vec3& v = velocity.gpu()[i];
    v += acceleration.gpu()[i] * dt;
    prescribe(v, prescribed_velocity.gpu()[i]);
}

void update_velocity(Fields& f, Real dt) {
    const int n = int(f.N);
    constexpr int threads = 256;
    update_velocity_kernel<<<blocks(n, threads), threads>>>(
        f.acceleration, f.prescribed_velocity, dt, f.velocity);
    SPH_CUDA(cudaGetLastError());
}

} // namespace sph
