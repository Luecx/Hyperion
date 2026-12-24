#pragma once

#include "core/fields.hpp"
#include "core/viscosity.hpp"

namespace sph {

// Query CUB workspace requirements, once before the simulation.
size_t sorting_workspace(Fields& f);
size_t grid_workspace(Fields& f);
size_t neighbors_workspace(Fields& f);

void compute_keys(Fields& f, Real width, Vec3 origin);
void sort_particles(Fields& f);
void build_grid(Fields& f, Real width, Vec3 origin);
void count_neighbors(Fields& f, Real radius);
void scan_neighbor_counts(Fields& f, bool cache_gradients);
void build_neighbors(Fields& f, Real radius);
void store_reference_positions(Fields& f);

void compute_correction(Fields& f, Real h, bool enabled, bool cache_gradients, bool profile);
void compute_weighted_stress(Fields& f);

// Pair interactions: momentum resets acceleration and energy_rate, others add.
void compute_momentum(Fields& f, Real h, bool cache_gradients);
void add_viscosity(Fields& f, const Viscosity& viscosity, Real h, bool cache_gradients);
void update_velocity(Fields& f, Real dt);

void compute_kinematics(Fields& f, Real h, bool cache_gradients);

// Material-independent state updates around the material pipeline.
void update_energy(Fields& f, Real dt);  // uses stress and density of the previous step
void update_density(Fields& f, Real dt);
void assemble_stress(Fields& f);
void update_positions(Fields& f, Real dt, Real width, Vec3 origin, Real skin);

// Optional debug tracing, disabled in normal runs.
void compute_density_sum(Fields& f, Real h);
void find_trace_index(Fields& f, Index target);
void trace_before(Fields& f, Real h, bool renormalize);
void trace_after(Fields& f);

} // namespace sph
