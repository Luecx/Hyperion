#pragma once

#include "core/types.hpp"

namespace sph {

// Why a particle no longer carries shear. Bits, since both can apply.
enum FailedFlag : unsigned char { failed_spall = 1, failed_damage = 2 };

// Snapshot of the common material history for output and diagnostics only.
// The solver itself stores separate fields. Unused quantities are zero.
struct History {
    Real plastic_strain{};
    Real damage{};
    bool spalled{};
};

SPH_HD inline History read_history(
    const Real* plastic_strain, const Real* damage, const unsigned char* failed, int i) {
    return {plastic_strain ? plastic_strain[i] : Real(0),
        damage ? damage[i] : Real(0), (failed[i] & failed_spall) != 0};
}

} // namespace sph
