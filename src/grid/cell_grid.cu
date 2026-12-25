#include "grid/cell_grid.h"
#include "grid/morton.h"
#include <cub/cub.cuh>
#include <thrust/iterator/counting_iterator.h>

namespace sph {

// Marks each particle whose key differs from the one before it
__global__ void mark_starts_kernel(int n, const Field<Key> sorted_keys, Field<Byte> starts) {
    const int i = int(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;

    const Key* keys = sorted_keys.gpu();
    starts.gpu()[i] = keys[i] != invalid_key && (i == 0 || keys[i] != keys[i - 1]);
}

// Stores the key of each cell and the end of the last cell
__global__ void store_cell_keys_kernel(int n, const Field<Key> sorted_keys, CellGrid grid) {
    const int c = int(blockIdx.x) * blockDim.x + threadIdx.x;
    if (c >= grid.count()) return;

    const Key* keys    = sorted_keys.gpu();
    int*       offsets = grid.offsets.gpu();
    grid.keys.gpu()[c] = keys[offsets[c]];

    if (c + 1 < grid.count()) return;

    // Invalid particles are sorted to the end. The last cell stops at the first one.
    int first = offsets[c], last = n;
    while (first < last) {
        const int middle = first + (last - first) / 2;
        if (keys[middle] == invalid_key) last = middle;
        else first = middle + 1;
    }
    offsets[c + 1] = first;
}

// Binary search for the cell with the given key, -1 if it is not occupied
__device__ int find_cell(const CellGrid& grid, Key key) {
    if (key == invalid_key) return -1;

    const Key* keys = grid.keys.gpu();
    int first = 0, last = grid.count();
    while (first < last) {
        const int middle = first + (last - first) / 2;
        if (keys[middle] < key) first = middle + 1;
        else last = middle;
    }
    return first < grid.count() && keys[first] == key ? first : -1;
}

// Lists the occupied cells around each cell and assigns the particles to it
__global__ void connect_cells_kernel(const Field<Vec3> position, CellGrid grid) {
    const int c = int(blockIdx.x) * blockDim.x + threadIdx.x;
    if (c >= grid.count()) return;

    const int begin = grid.offsets.gpu()[c];
    const int end   = grid.offsets.gpu()[c + 1];

    // All particles of a cell share its coordinates, so the first one is enough
    const CellCoord cell = grid.cell_of(position.gpu()[begin]);
    int* neighbors = grid.neighbors.gpu() + size_t(c) * CellGrid::max_neighbors;
    int  found     = 0;

    for (int z = -1; z <= 1; ++z)
        for (int y = -1; y <= 1; ++y)
            for (int x = -1; x <= 1; ++x) {
                const int other = find_cell(grid, morton({cell.x + x, cell.y + y, cell.z + z}));
                if (other >= 0) neighbors[found++] = other;
            }

    grid.neighbor_counts.gpu()[c] = found;
    for (int i = begin; i < end; ++i) grid.particle_cell.gpu()[i] = c;
}

CellGrid::CellGrid(size_t particles, Vec3 origin, Real width)
    : keys(checked_count(particles)),
      offsets(particles + 1),
      particle_cell(particles),
      origin_(origin),
      width_(width),
      starts_(particles),
      gpu_count_(1) {
    if (!(width > 0)) throw std::invalid_argument("cell width must be positive");

    keys.malloc_gpu();
    offsets.malloc_gpu();
    particle_cell.malloc_gpu();
    starts_.malloc_gpu();
    gpu_count_.malloc_gpu();

    // CUB only reports the required size if the workspace pointer is null
    size_t bytes = 0;
    SPH_CUDA(cub::DeviceSelect::Flagged(nullptr, bytes, thrust::counting_iterator<int>(0),
        starts_.gpu(), static_cast<int*>(nullptr), static_cast<int*>(nullptr), int(starts_.size())));
    workspace_.resize_discard(bytes);
    workspace_.malloc_gpu();
}

void CellGrid::build(
    const Field<Key>&  sorted_keys,
    const Field<Vec3>& position) {

    const int n = int(particle_cell.size());
    if (sorted_keys.size() != size_t(n) || position.size() != size_t(n))
        throw std::invalid_argument("cell grid: wrong number of particles");

    // The first particle of each cell gives the start of that cell
    constexpr int threads = 256;
    mark_starts_kernel<<<blocks(n, threads), threads>>>(n, sorted_keys, starts_);
    SPH_CUDA(cudaGetLastError());

    size_t bytes = workspace_.size();
    SPH_CUDA(cub::DeviceSelect::Flagged(workspace_.gpu(), bytes, thrust::counting_iterator<int>(0),
        starts_.gpu(), offsets.gpu(), gpu_count_.gpu(), n));

    gpu_count_.sync_cpu();
    count_ = gpu_count_.cpu()[0];
    if (count_ < 0 || count_ > n) throw std::runtime_error("invalid cell count");

    // Particles outside the grid keep the value -1
    SPH_CUDA(cudaMemsetAsync(particle_cell.gpu(), 0xff, size_t(n) * sizeof(int), 0));
    if (!count_) {
        SPH_CUDA(cudaMemsetAsync(offsets.gpu(), 0, sizeof(int), 0));
        return;
    }

    neighbor_counts.resize_discard(size_t(count_));
    neighbor_counts.malloc_gpu();
    neighbors.resize_discard(size_t(count_) * max_neighbors);
    neighbors.malloc_gpu();

    store_cell_keys_kernel<<<blocks(count_, threads), threads>>>(n, sorted_keys, *this);
    SPH_CUDA(cudaGetLastError());
    connect_cells_kernel<<<blocks(count_, threads), threads>>>(position, *this);
    SPH_CUDA(cudaGetLastError());
}

} // namespace sph
