#pragma once
#include <array>
#include <stdexcept>
#include "materials/history.h"
#include "materials/material_point.h"
#include "math/finite.h"

namespace sph {

// Tensile cutoff (LS-DYNA SPALL=3): below the negative limit the particle
// permanently loses shear strength and cannot carry tension any more.
struct SpallCutoff {
    static constexpr int state_size = 0;
    static constexpr std::array<const char*, state_size> state_names{}; // for the output

    SPH_HD void init(const MaterialPoint& p, State state) const;
    SPH_HD void update(const MaterialPoint& p, State state) const;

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

SPH_HD inline void SpallCutoff::init(const MaterialPoint&, State) const {}

SPH_HD inline void SpallCutoff::update(const MaterialPoint& p, State) const {
    spall_update(*this, p.pressure, p.failed);
}

} // namespace sph
