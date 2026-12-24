#pragma once

#include "materials/pipeline.hpp"
#include "materials/linear_eos.hpp"
#include "materials/gruneisen.hpp"
#include "materials/spall.hpp"
#include "materials/linear_elastic.hpp"
#include "materials/johnson_cook.hpp"
#include "materials/johnson_cook_damage.hpp"

namespace sph {

// GPU side of every model, implemented in the model's own .cu file:
//   launch          one kernel over all particles, skipping inactive rows
//   register_state  persistent per-particle scalars the model needs (optional)
void launch(Fields& f, const ModelRow<LinearEos>* table, Real dt);
void launch(Fields& f, const ModelRow<Gruneisen>* table, Real dt);
void launch(Fields& f, const ModelRow<SpallCutoff>* table, Real dt);
void launch(Fields& f, const ModelRow<LinearElastic>* table, Real dt);
void launch(Fields& f, const ModelRow<JohnsonCook>* table, Real dt);
void launch(Fields& f, const ModelRow<JohnsonCookDamage>* table, Real dt);

template<class Model> void register_state(Fields&, const Model&) {}
inline void register_state(Fields& f, const JohnsonCook&) { f.add_state(plastic_strain_state); }
inline void register_state(Fields& f, const JohnsonCookDamage&) { f.add_state(damage_state); }

} // namespace sph
