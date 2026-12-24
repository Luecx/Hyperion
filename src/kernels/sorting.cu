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
    const Real* pressure, const Real* sound_speed, const Sym3* deviator,
    const Sym3* stress, const Byte* failed, const Index* material, const Index* id,
    Vec3* position_sort, Vec3* velocity_sort,
    Real* mass_sort, Real* density_sort, Real* energy_sort,
    Real* pressure_sort, Real* sound_speed_sort, Sym3* deviator_sort,
    Sym3* stress_sort, Byte* failed_sort, Index* material_sort, Index* id_sort) {
    int i = int(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int j = permutation[i];
    position_sort[i] = position[j];
    velocity_sort[i] = velocity[j];
    mass_sort[i] = mass[j];
    density_sort[i] = density[j];
    energy_sort[i] = energy[j];
    pressure_sort[i] = pressure[j];
    sound_speed_sort[i] = sound_speed[j];
    deviator_sort[i] = deviator[j];
    stress_sort[i] = stress[j];
    failed_sort[i] = failed[j];
    material_sort[i] = material[j];
    id_sort[i] = id[j];
}

// State registered by material models, one launch per field.
__global__ void reorder_state_kernel(int n, const int* permutation, const Real* values, Real* sorted) {
    int i = int(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) sorted[i] = values[permutation[i]];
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
        f.energy.data(), f.pressure.data(), f.sound_speed.data(), f.deviator.data(),
        f.stress.data(), f.failed.data(), f.material.data(), f.id.data(),
        f.position_sort.data(), f.velocity_sort.data(), f.mass_sort.data(),
        f.density_sort.data(), f.energy_sort.data(), f.pressure_sort.data(),
        f.sound_speed_sort.data(), f.deviator_sort.data(), f.stress_sort.data(), f.failed_sort.data(),
        f.material_sort.data(), f.id_sort.data());
    SPH_CUDA(cudaGetLastError());
    f.position.swap(f.position_sort);
    f.velocity.swap(f.velocity_sort);
    f.mass.swap(f.mass_sort);
    f.density.swap(f.density_sort);
    f.energy.swap(f.energy_sort);
    f.pressure.swap(f.pressure_sort);
    f.sound_speed.swap(f.sound_speed_sort);
    f.deviator.swap(f.deviator_sort);
    f.stress.swap(f.stress_sort);
    f.failed.swap(f.failed_sort);
    f.material.swap(f.material_sort);
    f.id.swap(f.id_sort);

    for (auto& entry : f.states) {
        StateField& state = entry.second;
        reorder_state_kernel<<<blocks(int(f.N)), threads>>>(
            int(f.N), f.permutation.data(), state.values.data(), state.sorted.data());
        SPH_CUDA(cudaGetLastError());
        state.values.swap(state.sorted);
    }
}

} // namespace sph
