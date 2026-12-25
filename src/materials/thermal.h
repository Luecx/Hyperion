#pragma once

#include "core/function.h"
#include "math/finite.h"
#include "math/real.h"
#include <stdexcept>

namespace sph {

SPH_HD inline Real clamp_unit(Real x) {
    return x < 0 ? 0 : (x > 1 ? 1 : x);
}

// Homologous temperature from specific internal energy at constant heat capacity.
struct Thermal {
    Real heat_capacity{}, melt_temperature{}, reference_temperature{};

    SPH_HD Real homologous(Real specific_energy) const {
        return clamp_unit(specific_energy / (heat_capacity*(melt_temperature-reference_temperature)));
    }
    void validate() const {
        if (!finite(heat_capacity) || !finite(melt_temperature) || !finite(reference_temperature) ||
            heat_capacity <= 0 || melt_temperature <= reference_temperature)
            throw std::invalid_argument("invalid thermal parameters");
    }
};

} // namespace sph
