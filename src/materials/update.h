#pragma once
#include "data/fields.h"
#include "materials/material.h"

namespace sph {

// Sets the start values of all particles: energy, pressure, sound speed, state
void init_materials(Fields& f, const Field<Material>& materials);

// Runs the material models of all particles for one time step
void update_materials(Fields& f, const Field<Material>& materials, Real dt);

} // namespace sph
