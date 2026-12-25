#pragma once
#include "core/function.h"
#include "grid/cell.h"
#include "math/ints.h"

namespace sph {

// Spreads the lowest 21 bits of x so that two zero bits follow each bit:
// ...cba becomes ...c00b00a.
SPH_HD inline Key spread21(Key x) {
    x &= 0x1fffffULL;
    x = (x | (x << 32)) & 0x1f00000000ffffULL;
    x = (x | (x << 16)) & 0x1f0000ff0000ffULL;
    x = (x | (x << 8))  & 0x100f00f00f00f00fULL;
    x = (x | (x << 4))  & 0x10c30c30c30c30c3ULL;
    x = (x | (x << 2))  & 0x1249249249249249ULL;
    return x;
}

// Morton key of a cell: the bits of x, y and z are interleaved, so cells that
// are close in space mostly get similar keys. Every valid cell has its own key.
// Keys use only 63 bits, so they never equal invalid_key, which sorts last.
SPH_HD inline Key morton(CellCoord c) {
    if (!c.valid()) return invalid_key;

    // Shift the coordinates so that they are never negative
    const Key x = Key(c.x + cell_bias);
    const Key y = Key(c.y + cell_bias);
    const Key z = Key(c.z + cell_bias);

    return spread21(x) | (spread21(y) << 1) | (spread21(z) << 2);
}

} // namespace sph
