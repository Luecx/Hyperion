#pragma once
#include <cuda/std/variant>
#include <stdexcept>
#include <string>
#include <vector>
#include "materials/gruneisen.h"
#include "materials/johnson_cook.h"
#include "materials/johnson_cook_damage.h"
#include "materials/linear_elastic.h"
#include "materials/linear_eos.h"
#include "materials/material_point.h"
#include "materials/newtonian_viscosity.h"
#include "materials/spall.h"
#include "materials/tait_eos.h"
#include "math/finite.h"

namespace sph {

// All material models. A new model needs its own header and its name here.
using MaterialModel = cuda::std::variant<
    LinearEos,
    Gruneisen,
    TaitEos,
    SpallCutoff,
    LinearElastic,
    JohnsonCook,
    NewtonianViscosity,
    JohnsonCookDamage>;

// A material is a density and a list of models, put together at runtime:
//
//   Material(rho).add(Gruneisen{...}).add(SpallCutoff{...}).add(JohnsonCook{...})
//
// The models run in the order in which they were added. Each one sees the
// results of the models before it. The order is not checked.
class Material {
public:
    static constexpr int max_models = 8;

    Material() = default;
    explicit Material(Real density) : density_(density) {
        if (!finite(density) || density <= 0) throw std::invalid_argument("invalid material density");
    }

    template<class Model>
    Material& add(const Model& model) {
        if (count_ == max_models) throw std::invalid_argument("too many models in one material");
        model.validate();
        models_[count_++] = model;
        state_size_ += Model::state_size;
        return *this;
    }

    SPH_HD Real density()    const { return density_; }
    SPH_HD int  state_size() const { return state_size_; }

    // Sets the start values of a particle
    SPH_HD void init(const MaterialPoint& p, State state) const {
        for_each(state, [&](const auto& model, State own) { model.init(p, own); });
    }

    // Moves the material of a particle forward by one time step
    SPH_HD void update(const MaterialPoint& p, State state) const {
        for_each(state, [&](const auto& model, State own) { model.update(p, own); });
    }

    // Value with the given name, zero if no model has it. Only for the output.
    Real read_state(const std::string& name, State state) const {
        Real value = 0;
        for (int k = 0; k < count_; ++k)
            cuda::std::visit([&](const auto& model) {
                for (int v = 0; v < model.state_size; ++v)
                    if (name == model.state_names[v]) value = state[v];
                state = state.skip(model.state_size);
            }, models_[k]);
        return value;
    }

    // Names of all values that the models keep. Only for the output.
    std::vector<std::string> state_names() const {
        std::vector<std::string> names;
        for (int k = 0; k < count_; ++k)
            cuda::std::visit([&](const auto& model) {
                names.insert(names.end(), model.state_names.begin(), model.state_names.end());
            }, models_[k]);
        return names;
    }

    // First model of this type, null if there is none. Only for the tests.
    template<class Model>
    const Model* find() const {
        for (int k = 0; k < count_; ++k)
            if (const Model* model = cuda::std::get_if<Model>(&models_[k])) return model;
        return nullptr;
    }
    int model_count() const { return count_; }

private:
    Real          density_    = 1;
    int           count_      = 0;
    int           state_size_ = 0;
    MaterialModel models_[max_models];

    // Calls function(model, state of this model) for each model in order
    template<class Function>
    SPH_HD void for_each(State state, Function function) const {
        for (int k = 0; k < count_; ++k)
            cuda::std::visit([&](const auto& model) {
                function(model, state);
                state = state.skip(model.state_size);
            }, models_[k]);
    }
};

} // namespace sph
