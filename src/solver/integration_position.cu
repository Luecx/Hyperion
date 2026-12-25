#include "solver/integration.h"

namespace sph {

// Moves each particle forward by one time step and checks whether the neighbor
// list is still valid.
//
//   x_new = x + dt * v
//
// in:     velocity        velocity of each particle, already updated in this step
//         reference_pos   position at the last neighbor search
//         dt              time step
//         limit2          square of the distance a particle may move from reference_pos
// in/out: position        position of each particle
// out:    status          rebuild_needed is set to 1 if any particle has moved too far,
//                         never reset here
__global__ void update_positions_kernel(
    const Field<Vec3>         velocity,
    const Field<Vec3>         reference_pos,
    const Real                dt,
    const Real                limit2,
          Field<Vec3>         position,
          Field<SolverStatus> status) {

    const int i = thread_index();
    if (i >= int(position.size())) return;

    const Vec3 next = position.gpu()[i] + velocity.gpu()[i] * dt;
    position.gpu()[i] = next;

    // Distance to the position at the last neighbor search
    const Vec3 d = next - reference_pos.gpu()[i];
    if (dot(d, d) >= limit2) atomicExch(&status.gpu()->rebuild_needed, 1);
}

void update_positions(
    Fields& f,
    Real    dt,
    Real    skin) {

    // Two particles can move towards each other, so each may use up half of the
    // skin. Slightly less leaves room for rounding errors. Without a skin the
    // limit is zero, so every step asks for a new list.
    const Real limit = Real(0.49) * skin;

    const int n = int(f.N);
    constexpr int threads = 256;
    update_positions_kernel<<<blocks(n, threads), threads>>>(
        f.velocity, f.reference_pos, dt, limit * limit,
        f.position, f.status);
    SPH_CUDA(cudaGetLastError());
}

void store_reference_positions(Fields& f) {
    SPH_CUDA(cudaMemcpyAsync(f.reference_pos.gpu(), f.position.gpu(), f.N * sizeof(Vec3), cudaMemcpyDeviceToDevice, 0));
    SPH_CUDA(cudaMemsetAsync(&f.status.gpu()->rebuild_needed, 0, sizeof(int), 0));
}

} // namespace sph
