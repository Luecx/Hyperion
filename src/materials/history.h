#pragma once
#include "core/function.h"
#include "math/real.h"

namespace sph {

// Reasons why a particle no longer carries shear. Both can apply at once.
enum FailedFlag : unsigned char {
    failed_spall  = 1,
    failed_damage = 2
};

// Copy of the material history of one particle, only for the output. The
// solver stores each quantity in its own field.
struct History {
    Real plastic_strain = 0;
    Real damage         = 0;
    bool spalled        = false;
};

// Reads the history of particle i. A null pointer means that no material model
// uses this quantity, so it stays zero.
SPH_HD inline History read_history(const Real* plastic_strain, const Real* damage,
                                   const unsigned char* failed, int i) {
    return {plastic_strain ? plastic_strain[i] : Real(0),
            damage ? damage[i] : Real(0),
            (failed[i] & failed_spall) != 0};
}

} // namespace sph
