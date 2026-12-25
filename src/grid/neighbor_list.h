#pragma once
#include "core/function.h"
#include "data/field.h"
#include "grid/cell_grid.h"
#include "grid/common.h"
#include "math/ints.h"

namespace sph {

// Neighbors of every particle, stored one after another in a single array.
// Each pair is listed twice, once for each of its two particles.
//
// Can be passed to a kernel by value, like CellGrid.
class NeighborList {
public:
    Field<Offset> offsets;    // neighbors of particle i: offsets[i] to offsets[i + 1] - 1
    Field<int>    neighbors;  // particle indices, count() entries

    explicit NeighborList(size_t particles);

    // Finds all particles closer than radius. The grid must have been built from
    // the same positions, and its cells must be at least as wide as radius.
    // Throws if the second pass does not find the same neighbors as the first one.
    void build(
        const Field<Vec3>& position,
        const CellGrid&    grid,
              Real         radius);

    // Neighbors of one particle, for a loop such as
    // for (const int j : list.of(i)) { ... }
    struct Range {
        const int* first;
        const int* last;

        SPH_HD const int* begin() const { return first; }
        SPH_HD const int* end()   const { return last; }
    };

    // Only for kernels, the indices are read from the GPU
    SPH_HD Range of(int i) const {
        return {neighbors.gpu() + offsets.gpu()[i], neighbors.gpu() + offsets.gpu()[i + 1]};
    }

    // Number of entries over all particles
    SPH_HD Offset count() const { return count_; }

private:
    Offset        count_ = 0;
    Field<Offset> counts_;     // neighbors per particle, followed by a zero
    Field<int>    mismatch_;   // set to 1 if the two passes disagree
    Field<Byte>   workspace_;  // temporary memory of the running sum
};

} // namespace sph
