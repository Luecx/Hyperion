#pragma once
#include "core/function.h"
#include "data/field.h"
#include "grid/cell.h"
#include "grid/common.h"
#include "math/ints.h"

namespace sph {

// Sparse grid that stores only the occupied cells. Expects particles that are
// already sorted by Morton key, so each cell is one contiguous range.
//
// Can be passed to a kernel by value. The copy only holds the pointers, so the
// original must outlive it.
class CellGrid {
public:
    // A cell and the 26 cells around it
    static constexpr int max_neighbors = 27;

    Field<Key>  keys;             // Morton key of each occupied cell, ascending
    Field<int>  offsets;          // particles of cell c: offsets[c] to offsets[c + 1] - 1
    Field<int>  particle_cell;    // cell of each particle, -1 outside the grid
    Field<int>  neighbor_counts;  // number of occupied cells around each cell, itself included
    Field<int>  neighbors;        // max_neighbors entries per cell, the first neighbor_counts[c] are used

    CellGrid(size_t particles, Vec3 origin, Real width);

    // Rebuilds the grid. Both inputs must be in sorted order.
    void build(
        const Field<Key>&  sorted_keys,
        const Field<Vec3>& position);

    // Number of occupied cells
    SPH_HD int count() const { return count_; }

    // Cell that contains position p, invalid if p is outside the grid
    SPH_HD CellCoord cell_of(Vec3 p) const { return CellCoord::from_position(p, origin_, width_); }

private:
    Vec3 origin_;
    Real width_;
    int  count_ = 0;

    // Only needed while building
    Field<Byte> starts_;     // 1 for the first particle of each cell
    Field<int>  gpu_count_;  // result of the select step
    Field<Byte> workspace_;  // temporary memory of the select step
};

} // namespace sph
