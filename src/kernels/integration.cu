#include "kernels/kernels.hpp"

namespace sph {

__global__ void update_positions_kernel(
    int n, Vec3* position, const Vec3* velocity, Real dt, Real width, Vec3 origin,
    const Vec3* reference, Real threshold2, const int* step_active,
    int* rebuild_needed, int* error) {
    int i = int(blockIdx.x) * blockDim.x + threadIdx.x;
    // Do not read rebuild_needed here: other threads in this kernel write it.
    if (i >= n || !*step_active) return;

    const Vec3 x = position[i] + velocity[i] * dt;
    if (!finite(x)) { atomicOr(error, invalid_state); return; }
    CellCoord coord{};
    if (!cell_coordinate(x, origin, width, coord)) atomicOr(error, invalid_coordinate);
    position[i] = x;

    // Fuse the validity check into the drift; no extra kernel or reduction.
    const Vec3 d = x - reference[i];
    if (!finite(d) || dot(d,d) >= threshold2)
        atomicExch(rebuild_needed, 1);
}

void update_positions(Fields& f, Real dt, Real width, Vec3 origin, Real skin) {
    const Real threshold = Real(0.49) * skin;
    update_positions_kernel<<<blocks(int(f.N)), threads>>>(
        int(f.N), f.position.data(), f.velocity.data(), dt, width, origin,
        f.reference_pos.data(), threshold * threshold, f.step_active.data(),
        f.rebuild_needed.data(), f.error.data());
    SPH_CUDA(cudaGetLastError());
}

} // namespace sph
