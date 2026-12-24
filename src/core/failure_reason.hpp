#pragma once

#include "core/types.hpp"

namespace sph {

enum class FailureReason : int {
    none, density, energy, stress, position, velocity, coordinate,
    eos_reference_density, eos_compression_pole, eos_pressure,
    jc_input, jc_trial_stress, jc_initial_yield, jc_return_bracket,
    jc_flow_stress, jc_result,
    damage_input, damage_singularity, damage_fracture_strain, damage_result, correction_matrix
};

SPH_HD inline bool fail(FailureReason* out, FailureReason reason) {
    if (out) *out = reason;
    return false;
}

} // namespace sph
