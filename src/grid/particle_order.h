#pragma once
#include "data/field.h"
#include "grid/cell_grid.h"
#include "grid/common.h"
#include "math/ints.h"

namespace sph {

// Order that sorts the particles by the Morton key of their cell.
// compute() finds the order, apply() moves the particle fields into it.
class ParticleOrder {
public:
    // Both fields have one entry per particle and describe the order after
    // sorting. Example with three particles A, B and C:
    //
    //   before:       A   B   C
    //   cell key:    30  10  20
    //
    //   after:        B   C   A
    //   sorted_keys: 10  20  30
    //   permutation:  1   2   0
    //
    // sorted_keys[i]: key of the cell that contains the particle now at place i.
    //                 Invalid keys come last. CellGrid::build() uses it to find
    //                 where one cell ends and the next one begins.
    // permutation[i]: place of that particle before sorting. apply() uses it to
    //                 bring all other particle fields into the same order.
    Field<Key> sorted_keys;
    Field<int> permutation;

    explicit ParticleOrder(size_t particles);

    // Computes the order for unsorted positions. Particles outside the grid get
    // an invalid key and come last. This is not checked here, see check_state().
    void compute(
        const Field<Vec3>& position,
        const CellGrid&    grid);

    // Brings one field into the new order. The buffer needs the same size as the
    // field, its contents are lost.
    template<class T>
    void apply(
        Field<T>& values,
        Field<T>& buffer) const;

private:
    // Input of the sort
    Field<Key> keys_;
    Field<int> indices_;

    // Temporary memory of the sort
    Field<Byte> workspace_;
};

} // namespace sph
