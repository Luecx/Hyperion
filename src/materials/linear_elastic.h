#pragma once
#include <array>
#include <stdexcept>
#include "materials/deviator.h"
#include "materials/material_point.h"
#include "math/finite.h"

namespace sph {

struct LinearElastic {
    static constexpr int state_size = 0;
    static constexpr std::array<const char*, state_size> state_names{}; // for the output

    SPH_HD void init(const MaterialPoint& p, State state) const;
    SPH_HD void update(const MaterialPoint& p, State state) const;

    Real shear{};

    void validate() const {
        if (!finite(shear) || shear <= 0) throw std::invalid_argument("invalid shear modulus");
    }
};

SPH_HD inline void LinearElastic::init(const MaterialPoint&, State) const {}

SPH_HD inline void LinearElastic::update(const MaterialPoint& p, State) const {
    p.deviator = p.failed ? Sym3{} : deviatoric_trial(p.deviator, p.velocity_grad, shear, p.dt);
    p.plastic_increment = 0;
}

} // namespace sph
