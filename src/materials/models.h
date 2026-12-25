#pragma once

#include "materials/pipeline.h"
#include "materials/linear_eos.h"
#include "materials/gruneisen.h"
#include "materials/spall.h"
#include "materials/linear_elastic.h"
#include "materials/johnson_cook.h"
#include "materials/johnson_cook_damage.h"

namespace sph {

// GPU side of every model, implemented in the model's own .cu file:
//   launch          one kernel over all particles, skipping inactive rows
//   register_state  persistent per-particle scalars the model needs (optional)
void launch(Fields& f, const Field<ModelRow<LinearEos>>& table, Real dt);
void launch(Fields& f, const Field<ModelRow<Gruneisen>>& table, Real dt);
void launch(Fields& f, const Field<ModelRow<SpallCutoff>>& table, Real dt);
void launch(Fields& f, const Field<ModelRow<LinearElastic>>& table, Real dt);
void launch(Fields& f, const Field<ModelRow<JohnsonCook>>& table, Real dt);
void launch(Fields& f, const Field<ModelRow<JohnsonCookDamage>>& table, Real dt);

template<class Model> void register_state(Fields&, const Model&) {}
inline void register_state(Fields& f, const JohnsonCook&) { f.add_state(plastic_strain_state); }
inline void register_state(Fields& f, const JohnsonCookDamage&) { f.add_state(damage_state); }

} // namespace sph
