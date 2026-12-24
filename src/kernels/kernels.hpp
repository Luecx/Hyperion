#pragma once

#include "core/fields.hpp"
#include "model.hpp"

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
void update_momentum(Fields& f, Real h, Real dt, bool cache_gradients);
void compute_kinematics(Fields& f, Real h, bool cache_gradients);
void update_material(Fields& f, Index id, ElasticMaterial m, Real dt);
void update_johnson_cook(Fields& f, Index id, Material m, Real dt);
void update_positions(Fields& f, Real dt, Real width, Vec3 origin, Real skin);

// Optional debug tracing, disabled in normal runs.
void compute_density_sum(Fields& f, Real h);
void find_trace_index(Fields& f, Index target);
void trace_before(Fields& f, Real h, bool renormalize);
void trace_after(Fields& f);

} // namespace sph
