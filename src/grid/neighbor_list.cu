#include "grid/neighbor_list.h"
#include <cub/cub.cuh>

namespace sph {

// Goes through all particles in the cells around particle i and returns how
// many are closer than radius. If row is not null, their indices are stored
// there, but never more than capacity.
__device__ Offset collect_neighbors(int i, const Vec3* position, const CellGrid& grid, Real radius,
                                    int* row, Offset capacity) {
    const int cell = grid.particle_cell.gpu()[i];
    if (cell < 0) return 0;

    const int* offsets = grid.offsets.gpu();
    const int* cells   = grid.neighbors.gpu() + size_t(cell) * CellGrid::max_neighbors;
    const int  n_cells = grid.neighbor_counts.gpu()[cell];

    const Vec3 xi      = position[i];
    const Real radius2 = radius * radius;
    Offset found = 0;

    for (int k = 0; k < n_cells; ++k)
        for (int j = offsets[cells[k]]; j < offsets[cells[k] + 1]; ++j) {
            if (i == j) continue;
            const Vec3 d = xi - position[j];
            if (dot(d, d) >= radius2) continue;
            if (row && found < capacity) row[found] = j;
            ++found;
        }
    return found;
}

// First pass: only counts, so that the array can be allocated
__global__ void count_neighbors_kernel(int n, const Field<Vec3> position, const CellGrid grid, Real radius,
                                       Field<Offset> counts) {
    const int i = int(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;

    counts.gpu()[i] = collect_neighbors(i, position.gpu(), grid, radius, nullptr, 0);
    if (i == 0) counts.gpu()[n] = 0;
}

// Second pass: stores the indices. Sets mismatch if it does not find as many
// neighbors as the first pass. This is no property of a particle, so
// check_state() cannot see it. The CPU reads it in build().
__global__ void store_neighbors_kernel(int n, const Field<Vec3> position, const CellGrid grid, Real radius,
                                       NeighborList list, Field<int> mismatch) {
    const int i = int(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;

    const Offset begin    = list.offsets.gpu()[i];
    const Offset capacity = list.offsets.gpu()[i + 1] - begin;
    const Offset found = collect_neighbors(i, position.gpu(), grid, radius, list.neighbors.gpu() + begin, capacity);
    if (found != capacity) atomicExch(mismatch.gpu(), 1);
}

NeighborList::NeighborList(size_t particles)
    : offsets(checked_count(particles) + 1),
      counts_(particles + 1),
      mismatch_(1) {
    offsets.malloc_gpu();
    counts_.malloc_gpu();
    mismatch_.malloc_gpu();

    // CUB only reports the required size if the workspace pointer is null
    size_t bytes = 0;
    SPH_CUDA(cub::DeviceScan::ExclusiveSum(nullptr, bytes,
        counts_.gpu(), static_cast<Offset*>(nullptr), int(counts_.size())));
    workspace_.resize_discard(bytes);
    workspace_.malloc_gpu();
}

void NeighborList::build(
    const Field<Vec3>& position,
    const CellGrid&    grid,
          Real         radius) {

    const int n = int(counts_.size()) - 1;
    if (position.size() != size_t(n)) throw std::invalid_argument("neighbor list: wrong number of particles");

    constexpr int count_threads = 256;
    count_neighbors_kernel<<<blocks(n, count_threads), count_threads>>>(n, position, grid, radius, counts_);
    SPH_CUDA(cudaGetLastError());

    // The running sum of the counts gives the start of each row
    size_t bytes = workspace_.size();
    SPH_CUDA(cub::DeviceScan::ExclusiveSum(workspace_.gpu(), bytes, counts_.gpu(), offsets.gpu(), n + 1));

    // Only the last entry is needed on the CPU: the total number of neighbors
    SPH_CUDA(cudaMemcpy(&count_, offsets.gpu() + n, sizeof(Offset), cudaMemcpyDeviceToHost));
    if (count_ > Offset(n) * Offset(n - 1)) throw std::runtime_error("invalid neighbor count");

    neighbors.resize_discard(size_t(count_));
    if (!count_) return;
    neighbors.malloc_gpu();

    SPH_CUDA(cudaMemsetAsync(mismatch_.gpu(), 0, sizeof(int), 0));
    constexpr int store_threads = 32;
    store_neighbors_kernel<<<blocks(n, store_threads), store_threads>>>(n, position, grid, radius, *this, mismatch_);
    SPH_CUDA(cudaGetLastError());

    mismatch_.sync_cpu();
    if (mismatch_.cpu()[0]) throw std::runtime_error("neighbor list: the two passes found different neighbors");
}

} // namespace sph
