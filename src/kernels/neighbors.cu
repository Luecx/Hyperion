#include "kernels/kernels.hpp"
#include <cub/cub.cuh>

namespace sph {

// Shared loop for both CSR passes. The bool is a compile-time constant:
// counting stores no indices; filling writes the already allocated row.
template<bool Fill>
__device__ Offset collect_neighbors(
    int i, const Vec3* position, Real radius, const int* particle_cell,
    const int* cell_offsets, const int* cell_counts, const int* cell_neighbors,
    int* neighbors, Offset start, Offset end) {
    const int cell = particle_cell[i];
    if (cell < 0) return 0;
    const Vec3 xi = position[i];
    const Real radius2 = radius * radius;
    Offset count = 0;
    for (int k = 0; k < cell_counts[cell]; ++k) {
        const int c = cell_neighbors[size_t(cell) * adjacent_cells + k];
        for (int j = cell_offsets[c]; j < cell_offsets[c + 1]; ++j) {
            if (i == j) continue;
            const Vec3 d = xi - position[j];
            if (dot(d,d) >= radius2) continue;
            if constexpr (Fill) {
                if (start + count < end) neighbors[start + count] = j;
            }
            ++count;
        }
    }
    return count;
}

__global__ void count_neighbors_kernel(
    int n, const Vec3* position, Real radius, const int* particle_cell,
    const int* cell_offsets, const int* cell_counts, const int* cell_neighbors, Offset* counts) {
    int i = int(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    counts[i] = collect_neighbors<false>(i, position, radius, particle_cell,
        cell_offsets, cell_counts, cell_neighbors, nullptr, 0, 0);
    if (i == 0) counts[n] = 0;
}

__global__ void build_neighbors_kernel(
    int n, const Vec3* position, Real radius, const int* particle_cell,
    const int* cell_offsets, const int* cell_counts, const int* cell_neighbors,
    const Offset* offsets, int* neighbors, int* error) {
    int i = int(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    Offset count = collect_neighbors<true>(i, position, radius, particle_cell,
        cell_offsets, cell_counts, cell_neighbors, neighbors, offsets[i], offsets[i+1]);
    if (count != offsets[i+1] - offsets[i]) atomicOr(error, neighbor_mismatch);
}

size_t neighbors_workspace(Fields& f) {
    size_t bytes = 0;
    SPH_CUDA(cub::DeviceScan::ExclusiveSum(nullptr, bytes,
        f.neighbor_counts.data(), f.neighbor_offsets.data(), int(f.N + 1)));
    return bytes;
}

void count_neighbors(Fields& f, Real radius) {
    count_neighbors_kernel<<<blocks(int(f.N)), threads>>>(
        int(f.N), f.position.data(), radius, f.particle_cell.data(), f.cell_offsets.data(),
        f.cell_neighbor_counts.data(), f.cell_neighbors.data(), f.neighbor_counts.data());
    SPH_CUDA(cudaGetLastError());
}

void scan_neighbor_counts(Fields& f, bool cache_gradients) {
    size_t bytes = f.temporary.size();
    SPH_CUDA(cub::DeviceScan::ExclusiveSum(f.temporary.data(), bytes,
        f.neighbor_counts.data(), f.neighbor_offsets.data(), int(f.N + 1)));
    Offset count = 0;
    SPH_CUDA(cudaMemcpy(&count, f.neighbor_offsets.data() + f.N, sizeof(Offset), cudaMemcpyDeviceToHost));
    f.resize_neighbors(count, cache_gradients);
}

void build_neighbors(Fields& f, Real radius) {
    build_neighbors_kernel<<<blocks(int(f.N)), threads>>>(
        int(f.N), f.position.data(), radius, f.particle_cell.data(), f.cell_offsets.data(),
        f.cell_neighbor_counts.data(), f.cell_neighbors.data(), f.neighbor_offsets.data(),
        f.neighbors.data(), f.error.data());
    SPH_CUDA(cudaGetLastError());
}

void store_reference_positions(Fields& f) {
    SPH_CUDA(cudaMemcpyAsync(f.reference_pos.data(), f.position.data(), f.N * sizeof(Vec3),
        cudaMemcpyDeviceToDevice, 0));
    SPH_CUDA(cudaMemsetAsync(f.rebuild_needed.data(), 0, sizeof(int), 0));
}

} // namespace sph
