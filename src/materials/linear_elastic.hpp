#pragma once

#include "materials/deviator.hpp"
#include "materials/material.hpp"

namespace sph {

struct LinearElastic {
    static constexpr Phase phase = Phase::strength;
    static constexpr const char* name = "linear_elastic";
    Real shear{};

    void validate() const {
        if (!finite(shear) || shear <= 0) throw std::invalid_argument("invalid shear modulus");
    }
};

} // namespace sph
