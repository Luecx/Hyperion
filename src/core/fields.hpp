#pragma once

#include "core/field.hpp"
#include "core/grid_cell.hpp"
#include "core/math.hpp"
#include "core/failure.hpp"
#include "core/trace.hpp"
#include <map>
#include <string>

namespace sph {

using Offset = uint64_t;
using Byte = unsigned char;
constexpr int adjacent_cells = 27;

enum ErrorFlag : int {
    invalid_coordinate = 1,
    invalid_state = 2,
    neighbor_mismatch = 4
};

// Names under which models share state. Any other name works as well;
// these are the ones shown in diagnostics.
inline constexpr const char* plastic_strain_state = "plastic_strain";
inline constexpr const char* damage_state = "damage";

// One persistent scalar per particle, registered by a material model.
struct StateField {
    Field<Real> values, sorted;
    explicit StateField(size_t n) : values(n), sorted(n) {}
};

// Every persistent GPU allocation used by the solver is declared here,
// except state registered by material models (see add_state).
// N is fixed during a simulation. Dynamic fields retain their capacity.
// All field sizes are element counts, not bytes (except Field<Byte>).
struct Fields {
    const size_t N;

    // Persistent particle state
    Field<Vec3>   position        {N};
    Field<Vec3>   velocity        {N};
    Field<Real>   mass            {N};
    Field<Real>   density         {N};
    Field<Real>   energy          {N};
    Field<Real>   pressure        {N};  // compression-positive, written by EOS and spall
    Field<Real>   sound_speed     {N};  // written by the EOS
    Field<Sym3>   deviator        {N};  // written by strength and damage; zero without a strength model
    Field<Sym3>   stress          {N};  // deviator - pressure*I, assembled after all material steps
    Field<Byte>   failed          {N};  // FailedFlag bits
    Field<Index>  material        {N};
    Field<Index>  id              {N};

    // Persistent state sorting buffers; swapped with the fields above.
    Field<Vec3>   position_sort   {N};
    Field<Vec3>   velocity_sort   {N};
    Field<Real>   mass_sort       {N};
    Field<Real>   density_sort    {N};
    Field<Real>   energy_sort     {N};
    Field<Real>   pressure_sort   {N};
    Field<Real>   sound_speed_sort{N};
    Field<Sym3>   deviator_sort   {N};
    Field<Sym3>   stress_sort     {N};
    Field<Byte>   failed_sort     {N};
    Field<Index>  material_sort   {N};
    Field<Index>  id_sort         {N};

    // State registered by material models at setup. Sorted automatically.
    std::map<std::string, StateField> states;

    // Kinematics / interaction state, overwritten each physical step
    Field<Vec3>   acceleration    {N};       // reset by momentum, then pair interactions add
    Field<Real>   energy_rate     {N};       // likewise; non-stress heating per unit mass
    Field<Real>   plastic_increment {N};     // written by every strength model
    Field<Real>   density_sum     {0}; // optional, overwritten at pre-drift geometry
    Field<Mat3>   velocity_grad   {N};
    Field<Sym3>   correction      {N};
    Field<Mat3>   weighted_stress {N};

    // Spatial sorting and sparse grid (at most N occupied cells)
    Field<Key>    keys            {N};
    Field<Key>    sorted_keys     {N};
    Field<int>    indices         {N};
    Field<int>    permutation     {N};
    Field<Byte>   cell_start      {N};
    Field<Key>    cell_keys       {N};
    Field<int>    cell_offsets    {N + 1};
    Field<int>    cell_count      {1};

    // Grid connectivity, resized to the occupied cell count C.
    Field<int>    particle_cell   {N};
    Field<int>    cell_neighbor_counts {0};  // C
    Field<int>    cell_neighbors       {0};  // C * 27

    // Buffered particle connectivity (CSR, P directed entries)
    Field<Vec3>   reference_pos   {N};
    Field<Offset> neighbor_counts {N + 1};   // sentinel count at N = 0
    Field<Offset> neighbor_offsets{N + 1};
    Field<int>    neighbors       {0};       // P
    Field<Vec3>   kernel_gradients{0};       // P, only if cache is enabled

    // Shared CUB scratch (sort, select, scan execute sequentially)
    Field<Byte>   temporary       {0};

    // Device-side solver status, checked only at batch boundaries
    Field<int>    rebuild_needed  {1};
    Field<int>    step_active     {1};
    Field<int>    accepted_steps  {1};
    Field<int>    error           {1};
    Field<FailureRecord> first_failure {1};
    uint64_t attempted_step = 0; // host-side launch metadata
    Field<int>    correction_errors        {1};
    Field<int>    trace_index     {0};
    Field<TraceRecord> trace_records {0};

    explicit Fields(size_t n) : N(validate(n)) {}

    // Zero-initialized. Models naming the same state share one field.
    Field<Real>& add_state(const std::string& name) {
        const auto [it, created] = states.try_emplace(name, N);
        if (created) SPH_CUDA(cudaMemset(it->second.values.data(), 0, N * sizeof(Real)));
        return it->second.values;
    }

    // Null if no model registered this state.
    Real* state(const std::string& name) {
        const auto it = states.find(name);
        return it == states.end() ? nullptr : it->second.values.data();
    }

    // Dynamic field dimensions are defined here as well, not in the kernels.
    void resize_cells(size_t C) {
        if (C > N || C > std::numeric_limits<size_t>::max() / adjacent_cells)
            throw std::length_error("invalid cell count");
        cell_neighbor_counts.resize_discard(C);
        cell_neighbors.resize_discard(C * adjacent_cells);
    }

    void resize_neighbors(Offset P, bool cache_gradients) {
        if (P > Offset(N) * Offset(N - 1) ||
            P > std::numeric_limits<size_t>::max() / sizeof(int) ||
            (cache_gradients && P > std::numeric_limits<size_t>::max() / sizeof(Vec3)))
            throw std::length_error("invalid neighbor count");
        neighbors.resize_discard(size_t(P));
        kernel_gradients.resize_discard(cache_gradients ? size_t(P) : 0);
    }

private:
    static size_t validate(size_t n) {
        if (n == 0 || n >= size_t(std::numeric_limits<int>::max()))
            throw std::invalid_argument("particle count must be in [1, INT_MAX-1]");
        return n;
    }
};

inline FailureView failure_view(Fields& f) {
    return {f.first_failure.data(),f.error.data(),f.attempted_step,
        f.id.data(),f.material.data(),f.position.data(),f.velocity.data(),
        f.density.data(),f.energy.data(),f.pressure.data(),f.stress.data(),
        f.state(plastic_strain_state),f.state(damage_state),f.failed.data(),
        f.velocity_grad.data()};
}

} // namespace sph
