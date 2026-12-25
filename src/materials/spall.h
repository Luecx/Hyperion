#pragma once

#include "materials/history.h"
#include "materials/material.h"

namespace sph {

// Tensile cutoff (LS-DYNA SPALL=3): below the negative limit the particle
// permanently loses shear strength and cannot carry tension any more.
struct SpallCutoff {
    static constexpr Phase phase = Phase::spall;
    static constexpr const char* name = "spall_cutoff";
    Real tensile_pressure{};

    void validate() const {
        if (!finite(tensile_pressure) || tensile_pressure >= 0)
            throw std::invalid_argument("tensile pressure limit must be negative");
    }
};

// NaN fails both comparisons, so it stays in the pressure.
SPH_HD inline void spall_update(const SpallCutoff& m, Real& pressure, unsigned char& failed) {
    if (pressure < m.tensile_pressure) failed |= failed_spall;
    if ((failed & failed_spall) && pressure < 0) pressure = 0;
}

} // namespace sph
