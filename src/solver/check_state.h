#pragma once
#include <stdint.h>
#include "data/fields.h"
#include "grid/cell_grid.h"

namespace sph {

// The only place that checks the particles for errors. Runs at the end of each
// time step, and once for the initial state with step 0. The first error is
// stored in f and stays on the GPU until throw_on_error() reads it.
//
// All other kernels calculate without checking anything. They must not hide an
// error: a function that has no valid result has to write NaN into it. NaN then
// reaches the velocity, energy, density, stress or position in the same step.
void check_state(
          Fields&   f,
    const CellGrid& grid,
          uint64_t  step);

// Waits for the GPU and throws if check_state() has found an error. The message
// contains the step, the particle and the reason. Called after each batch of steps.
void throw_on_error(Fields& f);

} // namespace sph
