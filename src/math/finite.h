#pragma once
#include "real.h"
#include "vec3.h"
#include "mat3.h"
#include "sym3.h"
#include "core/function.h"

namespace sph {

// Check that a value is neither infinite nor NaN. NaN fails every comparison,
// so it is rejected as well. Vectors and matrices need all entries to be finite.
SPH_HD inline bool finite(Real a) { return a <= max_real && a >= -max_real; }
SPH_HD inline bool finite(Vec3 a) { return finite(a.x()) && finite(a.y()) && finite(a.z()); }
SPH_HD inline bool finite(Mat3 a) { for (int i = 0; i < 9; ++i) if (!finite(a.data[i])) return false; return true; }
SPH_HD inline bool finite(Sym3 a) { for (int i = 0; i < 6; ++i) if (!finite(a.data[i])) return false; return true; }

} // namespace sph
