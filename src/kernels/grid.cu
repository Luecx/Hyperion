#include "kernels/kernels.hpp"
#include <cub/cub.cuh>
#include <thrust/iterator/counting_iterator.h>

namespace sph {

__global__ void mark_cell_starts_kernel(int n, const Key* keys, Byte* start) {
    int i = int(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    start[i] = keys[i] != invalid_key && (i == 0 || keys[i] != keys[i - 1]);
}

__global__ void build_cell_keys_kernel(int n, const Key* keys, const int* count,
                                       Key* cell_keys, int* offsets) {
    int c = int(blockIdx.x) * blockDim.x + threadIdx.x;
    if (c >= *count) return;
    cell_keys[c] = keys[offsets[c]];
    if (c + 1 == *count) {
        // Invalid coordinates sort last; exclude them from the last cell.
        int first = offsets[c], last = n;
        while (first < last) {
            int middle = first + (last - first) / 2;
            if (keys[middle] == invalid_key) last = middle;
            else first = middle + 1;
        }
        offsets[c + 1] = first;
    }
}

__device__ int find_cell(const Key* keys, int count, Key key) {
    if (key == invalid_key) return -1;
    int first = 0, last = count;
    while (first < last) {
        int middle = first + (last - first) / 2;
        if (keys[middle] < key) first = middle + 1;
        else last = middle;
    }
    return first < count && keys[first] == key ? first : -1;
}

__global__ void cache_cell_connectivity_kernel(
    int count, const Vec3* position, Real width, Vec3 origin, const Key* cell_keys,
    const int* offsets, int* particle_cell, int* counts, int* neighbors) {
    int c = int(blockIdx.x) * blockDim.x + threadIdx.x;
    if (c >= count) return;
    CellCoord coord{};
    if (!cell_coordinate(position[offsets[c]], origin, width, coord)) {
        counts[c] = 0;
        return;
    }

    int total = 0;
    for (int z = -1; z <= 1; ++z)
        for (int y = -1; y <= 1; ++y)
            for (int x = -1; x <= 1; ++x) {
                int neighbor = find_cell(cell_keys, count, morton({coord.x+x, coord.y+y, coord.z+z}));
                if (neighbor >= 0) neighbors[size_t(c) * adjacent_cells + total++] = neighbor;
            }

    counts[c] = total;
    for (int i = offsets[c]; i < offsets[c + 1]; ++i) particle_cell[i] = c;
}

size_t grid_workspace(Fields& f) {
    size_t bytes = 0;
    SPH_CUDA(cub::DeviceSelect::Flagged(nullptr, bytes, thrust::counting_iterator<int>(0),
        f.cell_start.data(), f.cell_offsets.data(), f.cell_count.data(), int(f.N)));
    return bytes;
}

void build_grid(Fields& f, Real width, Vec3 origin) {
    mark_cell_starts_kernel<<<blocks(int(f.N)), threads>>>(
        int(f.N), f.sorted_keys.data(), f.cell_start.data());
    SPH_CUDA(cudaGetLastError());
    size_t bytes = f.temporary.size();
    SPH_CUDA(cub::DeviceSelect::Flagged(f.temporary.data(), bytes, thrust::counting_iterator<int>(0),
        f.cell_start.data(), f.cell_offsets.data(), f.cell_count.data(), int(f.N)));

    int count = 0;
    SPH_CUDA(cudaMemcpy(&count, f.cell_count.data(), sizeof(int), cudaMemcpyDeviceToHost));
    if (count < 0 || size_t(count) > f.N) throw std::runtime_error("invalid cell count");

    f.resize_cells(size_t(count));
    SPH_CUDA(cudaMemsetAsync(f.particle_cell.data(), 0xff, f.N * sizeof(int), 0));
    if (!count) {
        SPH_CUDA(cudaMemsetAsync(f.cell_offsets.data(), 0, sizeof(int), 0));
        return;
    }

    build_cell_keys_kernel<<<blocks(count), threads>>>(
        int(f.N), f.sorted_keys.data(), f.cell_count.data(), f.cell_keys.data(), f.cell_offsets.data());
    SPH_CUDA(cudaGetLastError());

    cache_cell_connectivity_kernel<<<blocks(count), threads>>>(
        count, f.position.data(), width, origin, f.cell_keys.data(), f.cell_offsets.data(),
        f.particle_cell.data(), f.cell_neighbor_counts.data(), f.cell_neighbors.data());
    SPH_CUDA(cudaGetLastError());
}

} // namespace sph
