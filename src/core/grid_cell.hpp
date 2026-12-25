#pragma once

#include "core/math.hpp"

namespace sph {

// Integer coordinates of a cell in the neighbor search grid.
struct CellCoord { int x, y, z; };

// Sort key of a cell. Cells close in space get similar keys.
using Key = uint64_t;
constexpr Key invalid_key = ~Key(0);

// Every coordinate lies in [-cell_bias, cell_bias), which fits in 21 bits.
constexpr int cell_bias = 1 << 20;

SPH_HD inline bool valid(CellCoord c) {
    return c.x >= -cell_bias && c.x < cell_bias
        && c.y >= -cell_bias && c.y < cell_bias
        && c.z >= -cell_bias && c.z < cell_bias;
}

// Cell containing the point p. False if p lies outside the grid range.
SPH_HD inline bool cell_coordinate(Vec3 p, Vec3 origin, Real width, CellCoord& c) {
    const Vec3 a = (p - origin) / width;
    if (!finite(a)
        || a.x < -cell_bias || a.x >= cell_bias
        || a.y < -cell_bias || a.y >= cell_bias
        || a.z < -cell_bias || a.z >= cell_bias) return false;

    c = {int(::floor(a.x)), int(::floor(a.y)), int(::floor(a.z))};
    return true;
}

// Moves bit k of a 21-bit number to bit 3k.
SPH_HD inline Key spread21(Key x) {
    x &= 0x1fffffULL;
    x = (x | (x << 32)) & 0x1f00000000ffffULL;
    x = (x | (x << 16)) & 0x1f0000ff0000ffULL;
    x = (x | (x << 8))  & 0x100f00f00f00f00fULL;
    x = (x | (x << 4))  & 0x10c30c30c30c30c3ULL;
    x = (x | (x << 2))  & 0x1249249249249249ULL;
    return x;
}

// Morton code: interleaves the bits of x, y and z. Unique for every valid cell.
SPH_HD inline Key morton(CellCoord c) {
    if (!valid(c)) return invalid_key;
    return spread21(Key(c.x + cell_bias))
        | (spread21(Key(c.y + cell_bias)) << 1)
        | (spread21(Key(c.z + cell_bias)) << 2);
}

} // namespace sph
