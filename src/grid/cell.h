#pragma once
#include <math.h>
#include "core/function.h"
#include "math/real.h"
#include "math/vec3.h"

namespace sph {

// Each axis covers the cells -cell_bias to cell_bias - 1.
// These are 2^21 cells, so a cell index fits into 21 bits.
constexpr int cell_bias = 1 << 20;

// Integer coordinates of a grid cell. Negative values are allowed.
struct CellCoord {
    int x, y, z;

    // Checks that the cell lies inside the supported range on all three axes
    SPH_HD bool valid() const {
        return x >= -cell_bias && x < cell_bias
            && y >= -cell_bias && y < cell_bias
            && z >= -cell_bias && z < cell_bias;
    }

    // Cell that contains position p, for a grid with the given origin and cell
    // width. Returns an invalid cell if p is outside the supported range.
    // NaN and infinity fail the comparisons, so they give an invalid cell too.
    SPH_HD static CellCoord from_position(Vec3 p, Vec3 origin, Real width) {
        const Vec3 a = (p - origin) / width;

        const bool inside = a.x() >= -cell_bias && a.x() < cell_bias
                         && a.y() >= -cell_bias && a.y() < cell_bias
                         && a.z() >= -cell_bias && a.z() < cell_bias;
        if (!inside) return {cell_bias, cell_bias, cell_bias};

        return {int(::floor(a.x())), int(::floor(a.y())), int(::floor(a.z()))};
    }
};

} // namespace sph
