#include "grid/particle_order.h"
#include "grid/morton.h"
#include "math/real.h"
#include "math/sym3.h"
#include "math/vec3.h"
#include <cub/cub.cuh>

namespace sph {

// Computes the Morton key of the cell that contains each particle.
//
// in:  position  position of each particle
//      grid      origin and cell width
// out: keys      Morton key of each particle, invalid_key if outside the grid
//      indices   0, 1, 2, ..., sorted together with the keys afterwards
__global__ void compute_keys_kernel(
    const Field<Vec3> position,
    const CellGrid    grid,
          Field<Key>  keys,
          Field<int>  indices) {

    const int i = thread_index();
    if (i >= int(position.size())) return;

    keys.gpu()[i]    = morton(grid.cell_of(position.gpu()[i]));
    indices.gpu()[i] = i;
}

// Copies the value of each particle to its new place.
//
// in:  permutation  previous place of each sorted particle
//      values       one or more values per particle, in the old order
// out: sorted       the same values in the new order
template<class T>
__global__ void apply_order_kernel(
    const Field<int> permutation,
    const Field<T>   values,
          Field<T>   sorted) {

    const int i = thread_index();
    if (i >= int(permutation.size())) return;

    const int    previous = permutation.gpu()[i];
    const size_t n        = permutation.size();

    // More than one value per particle: the values of each kind are one block
    for (size_t block = 0; block < values.size(); block += n)
        sorted.gpu()[block + i] = values.gpu()[block + previous];
}

ParticleOrder::ParticleOrder(size_t particles)
    : sorted_keys(checked_count(particles)),
      permutation(particles),
      keys_(particles),
      indices_(particles) {

    sorted_keys.malloc_gpu();
    permutation.malloc_gpu();
    keys_.malloc_gpu();
    indices_.malloc_gpu();

    // CUB only reports the required size if the workspace pointer is null
    size_t bytes = 0;
    SPH_CUDA(cub::DeviceRadixSort::SortPairs(
        nullptr, bytes,
        keys_.gpu(),    static_cast<Key*>(nullptr),
        indices_.gpu(), static_cast<int*>(nullptr),
        int(keys_.size())));
    workspace_.resize_discard(bytes);
    workspace_.malloc_gpu();
}

void ParticleOrder::compute(
    const Field<Vec3>& position,
    const CellGrid&    grid) {

    if (position.size() != keys_.size())
        throw std::invalid_argument("particle order: wrong number of particles");

    const int n = int(keys_.size());

    // Key and current index of each particle
    constexpr int threads = 256;
    compute_keys_kernel<<<blocks(n, threads), threads>>>(position, grid, keys_, indices_);
    SPH_CUDA(cudaGetLastError());

    // Sort by key. The indices move along and become the permutation.
    size_t bytes = workspace_.size();
    SPH_CUDA(cub::DeviceRadixSort::SortPairs(
        workspace_.gpu(), bytes,
        keys_.gpu(),    sorted_keys.gpu(),
        indices_.gpu(), permutation.gpu(),
        n));
}

template<class T>
void ParticleOrder::apply(
    Field<T>& values,
    Field<T>& buffer) const {

    if (values.size() % permutation.size() != 0 || buffer.size() != values.size())
        throw std::invalid_argument("particle order: wrong number of particles");

    const int n = int(permutation.size());

    // Write the sorted values into the buffer, then exchange both fields
    constexpr int threads = 256;
    apply_order_kernel<<<blocks(n, threads), threads>>>(permutation, values, buffer);
    SPH_CUDA(cudaGetLastError());
    values.swap(buffer);
}

// The kernel can only be compiled in this file, so every type is listed here
template void ParticleOrder::apply(Field<Real>&,  Field<Real>&)  const;
template void ParticleOrder::apply(Field<Vec3>&,  Field<Vec3>&)  const;
template void ParticleOrder::apply(Field<Sym3>&,  Field<Sym3>&)  const;
template void ParticleOrder::apply(Field<Index>&, Field<Index>&) const;
template void ParticleOrder::apply(Field<Byte>&,  Field<Byte>&)  const;

} // namespace sph
