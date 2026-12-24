#pragma once

#include "core/field.hpp"
#include "core/types.hpp"
#include "core/failure.hpp"
#include "core/trace.hpp"

namespace sph {

using Offset = uint64_t;
using Byte = unsigned char;
constexpr int adjacent_cells = 27;

enum ErrorFlag : int {
    invalid_coordinate = 1,
    invalid_state = 2,
    neighbor_mismatch = 4
};

// Every persistent GPU allocation used by the solver is declared here.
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
    Field<Sym3>   stress          {N};
    Field<JohnsonCookState> plastic_history {N};
    Field<Index>  material        {N};
    Field<Index>  id              {N};

    // Persistent state sorting buffers; swapped with the fields above.
    Field<Vec3>   position_sort   {N};
    Field<Vec3>   velocity_sort   {N};
    Field<Real>   mass_sort       {N};
    Field<Real>   density_sort    {N};
    Field<Real>   energy_sort     {N};
    Field<Sym3>   stress_sort     {N};
    Field<JohnsonCookState> plastic_history_sort {N};
    Field<Index>  material_sort   {N};
    Field<Index>  id_sort         {N};

    // Kinematics / interaction state, overwritten each physical step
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
        f.density.data(),f.energy.data(),f.stress.data(),f.plastic_history.data(),
        f.velocity_grad.data()};
}

} // namespace sph
