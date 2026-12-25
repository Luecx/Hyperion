#pragma once
#include <array>
#include <stdexcept>
#include "materials/deviator.h"
#include "materials/material_point.h"
#include "math/finite.h"

namespace sph {

// Friction of a Newtonian fluid. The deviator only depends on how fast the fluid
// deforms right now, not on how far it has deformed. It takes the place of a
// strength model. A failed particle keeps it, since a fluid has no strength to lose.
struct NewtonianViscosity {
    static constexpr int state_size = 0;
    static constexpr std::array<const char*, state_size> state_names{}; // for the output

    SPH_HD void init(const MaterialPoint& p, State state) const;
    SPH_HD void update(const MaterialPoint& p, State state) const;

    Real viscosity{};  // dynamic viscosity mu

    void validate() const {
        if (!finite(viscosity) || viscosity < 0) throw std::invalid_argument("invalid dynamic viscosity");
    }
};

// Deviator s = 2 mu dev(D), where D is the symmetric part of the velocity gradient
// L. All entries are NaN if there is no finite result.
SPH_HD inline Sym3 newtonian_stress(const Real viscosity, const Mat3& L) {
    const Sym3 D = {L(0, 0), L(1, 1), L(2, 2),
                    Real(0.5) * (L(0, 1) + L(1, 0)),
                    Real(0.5) * (L(0, 2) + L(2, 0)),
                    Real(0.5) * (L(1, 2) + L(2, 1))};
    const Sym3 s = deviator(D) * (2 * viscosity);
    return finite(s) ? s : Sym3::identity() * nan_real;
}

SPH_HD inline void NewtonianViscosity::init(const MaterialPoint&, State) const {}

SPH_HD inline void NewtonianViscosity::update(const MaterialPoint& p, State) const {
    p.deviator          = newtonian_stress(viscosity, p.velocity_grad);
    p.plastic_increment = 0;
}

} // namespace sph
