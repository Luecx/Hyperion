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
//         step_active     0 if the neighbor list is outdated, then nothing is done
// in/out: position        position of each particle
// out:    rebuild_needed  set to 1 if any particle has moved too far, never reset here
//
// A position that is not finite sets rebuild_needed too, so no further step runs
// with it before the solver has read the error.
__global__ void update_positions_kernel(
    const Field<Vec3> velocity,
    const Field<Vec3> reference_pos,
    const Real        dt,
    const Real        limit2,
    const Field<int>  step_active,
          Field<Vec3> position,
          Field<int>  rebuild_needed) {

    const int i = thread_index();

    // Do not read rebuild_needed here, other threads of this kernel write it
    if (i >= int(position.size()) || !*step_active.gpu()) return;

    const Vec3 next = position.gpu()[i] + velocity.gpu()[i] * dt;
    position.gpu()[i] = next;

    // Distance to the position at the last neighbor search. Written with ! because
    // every comparison with NaN is false.
    const Vec3 d = next - reference_pos.gpu()[i];
    if (!(dot(d, d) < limit2)) atomicExch(rebuild_needed.gpu(), 1);
}

void update_positions(
    Fields& f,
    Real    dt,
    Real    skin) {

    // Two particles can move towards each other, so each may use up half of the
    // skin. Slightly less leaves room for rounding errors.
    const Real limit = Real(0.49) * skin;

    const int n = int(f.N);
    update_positions_kernel<<<blocks(n), threads>>>(
        f.velocity, f.reference_pos, dt, limit * limit, f.step_active,
        f.position, f.rebuild_needed);
    SPH_CUDA(cudaGetLastError());
}

void store_reference_positions(Fields& f) {
    SPH_CUDA(cudaMemcpyAsync(f.reference_pos.gpu(), f.position.gpu(), f.N * sizeof(Vec3), cudaMemcpyDeviceToDevice, 0));
    SPH_CUDA(cudaMemsetAsync(f.rebuild_needed.gpu(), 0, sizeof(int), 0));
}

} // namespace sph
