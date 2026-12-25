#pragma once

#include "math/finite.h"
#include "math/real.h"
#include <any>
#include <array>
#include <stdexcept>

namespace sph {

// Material phases in execution order. The order is physical and therefore
// fixed: strength needs the energy, damage needs pressure and deviator.
// A material provides at most one model per phase.
enum class Phase : int { eos, spall, strength, damage, count };

// A material is a density plus an independent set of models, chosen at runtime:
//     Material(rho).use(Gruneisen{...}).use(SpallCutoff{...}).use(JohnsonCook{...})
// Without a strength model the deviatoric stress simply stays zero.
//
// A model is a plain parameter struct with
//     static constexpr Phase phase;  static constexpr const char* name;
//     void validate() const;         // throws std::invalid_argument
//     Real initial_energy(Real density) const;   // equations of state only
class Material {
    Real density_;
    Real initial_energy_{};
    std::array<std::any, size_t(Phase::count)> models_;

public:
    explicit Material(Real density) : density_(density) {
        if (!finite(density) || density <= 0) throw std::invalid_argument("invalid material density");
    }

    template<class Model>
    Material& use(const Model& model) {
        auto& slot = models_[size_t(Model::phase)];
        if (slot.has_value()) throw std::invalid_argument("material already has a model for this phase");
        model.validate();
        if constexpr (Model::phase == Phase::eos) initial_energy_ = model.initial_energy(density_);
        slot = model;
        return *this;
    }

    // Null if the material does not use this model.
    template<class Model>
    const Model* find() const { return std::any_cast<Model>(&models_[size_t(Model::phase)]); }

    bool has(Phase phase) const { return models_[size_t(phase)].has_value(); }
    int model_count() const {
        int count = 0;
        for (const auto& slot : models_) count += slot.has_value();
        return count;
    }
    Real density() const { return density_; }
    Real initial_energy() const { return initial_energy_; } // specific

    void validate() const {
        if (!has(Phase::eos)) throw std::invalid_argument("material needs an equation of state");
        if (has(Phase::damage) && !has(Phase::strength))
            throw std::invalid_argument("damage model needs a strength model");
    }
};

} // namespace sph
