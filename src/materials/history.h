#pragma once
#include "math/real.h"

namespace sph {

// Reasons why a particle no longer carries shear. Both can apply at once.
enum FailedFlag : unsigned char {
    failed_spall  = 1,
    failed_damage = 2
};

// Copy of the material history of one particle, only for the output. Values
// that no model of the material keeps stay zero.
struct History {
    Real plastic_strain = 0;
    Real damage         = 0;
    bool spalled        = false;
};

} // namespace sph
