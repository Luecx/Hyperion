#include "kernels/kernels.hpp"
#include <cub/cub.cuh>
#include <thrust/iterator/counting_iterator.h>

namespace sph {

__global__ void compute_keys_kernel(int n, const Vec3* position, Real width, Vec3 origin,
                                    Key* keys, int* indices, int* error) {
    int i = int(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    CellCoord c{};
    bool ok = cell_coordinate(position[i], origin, width, c);
    keys[i] = ok ? morton(c) : invalid_key;
    indices[i] = i;
    if (!ok) atomicOr(error, invalid_coordinate);
}

__global__ void reorder_kernel(
    int n, const int* permutation,
    const Vec3* position, const Vec3* velocity,
    const Real* mass, const Real* density, const Real* energy,
    const Sym3* stress, const JohnsonCookState* history, const Index* material, const Index* id,
    Vec3* position_sort, Vec3* velocity_sort,
    Real* mass_sort, Real* density_sort, Real* energy_sort,
    Sym3* stress_sort, JohnsonCookState* history_sort, Index* material_sort, Index* id_sort) {
    int i = int(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int j = permutation[i];
    position_sort[i] = position[j];
    velocity_sort[i] = velocity[j];
    mass_sort[i] = mass[j];
    density_sort[i] = density[j];
    energy_sort[i] = energy[j];
    stress_sort[i] = stress[j];
    history_sort[i] = history[j];
    material_sort[i] = material[j];
    id_sort[i] = id[j];
}

size_t sorting_workspace(Fields& f) {
    size_t bytes = 0;
    SPH_CUDA(cub::DeviceRadixSort::SortPairs(nullptr, bytes,
        f.keys.data(), f.sorted_keys.data(), f.indices.data(), f.permutation.data(), int(f.N), 0, 64));
    return bytes;
}

void compute_keys(Fields& f, Real width, Vec3 origin) {
    compute_keys_kernel<<<blocks(int(f.N)), threads>>>(
        int(f.N), f.position.data(), width, origin,
        f.keys.data(), f.indices.data(), f.error.data());
    SPH_CUDA(cudaGetLastError());
}

void sort_particles(Fields& f) {
    size_t bytes = f.temporary.size();
    SPH_CUDA(cub::DeviceRadixSort::SortPairs(f.temporary.data(), bytes,
        f.keys.data(), f.sorted_keys.data(), f.indices.data(), f.permutation.data(), int(f.N), 0, 64));
    reorder_kernel<<<blocks(int(f.N)), threads>>>(
        int(f.N), f.permutation.data(),
        f.position.data(), f.velocity.data(), f.mass.data(), f.density.data(),
        f.energy.data(), f.stress.data(), f.plastic_history.data(), f.material.data(), f.id.data(),
        f.position_sort.data(), f.velocity_sort.data(), f.mass_sort.data(),
        f.density_sort.data(), f.energy_sort.data(), f.stress_sort.data(), f.plastic_history_sort.data(),
        f.material_sort.data(), f.id_sort.data());
    SPH_CUDA(cudaGetLastError());
    f.position.swap(f.position_sort);
    f.velocity.swap(f.velocity_sort);
    f.mass.swap(f.mass_sort);
    f.density.swap(f.density_sort);
    f.energy.swap(f.energy_sort);
    f.stress.swap(f.stress_sort);
    f.plastic_history.swap(f.plastic_history_sort);
    f.material.swap(f.material_sort);
    f.id.swap(f.id_sort);
}

} // namespace sph
