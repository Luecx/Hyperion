#include "solver/solver.h"
#include "math/finite.h"
#include "solver/check_state.h"
#include "solver/integration.h"
#include "sph/forces.h"
#include "sph/interactions.h"
#include <stdexcept>

namespace sph {

namespace {

Config validate_config(Config c) {
    if (!finite(c.h) || !finite(c.dt) || c.h <= 0 || c.dt <= 0 || !finite(c.grid_origin) ||
        !finite(c.viscosity.alpha) || !finite(c.viscosity.beta) || c.viscosity.alpha < 0 || c.viscosity.beta < 0)
        throw std::invalid_argument("invalid simulation configuration");
    if (!(c.skin >= min_skin && c.skin <= max_skin) || c.check_every < 1 || c.check_every > max_check_every || c.log_every < 0)
        throw std::invalid_argument("invalid solver settings");
    return c;
}

// Sets all entries on the GPU to zero
template<class T>
void clear(Field<T>& field) {
    SPH_CUDA(cudaMemset(field.gpu(), 0, field.size() * sizeof(T)));
}

} // namespace

// ------------------------------------------------------------
// Numerical algorithm: in the order in which the kernels run.
// ------------------------------------------------------------

void Solver::rebuild_neighbors() {
    Fields& f = fields_;

    // The grid needs particles that are sorted by the cell they are in
    order_.compute(f.position, grid_);
    f.reorder(order_);
    grid_.build(order_.sorted_keys, f.position);

    neighbors_.build(f.position, grid_, search_radius_);
    store_reference_positions(f);
}

void Solver::iteration(uint64_t step, bool profile) {
    using P = Profiling;
    auto mark = [&](P::Stage stage) { if (profile) timing_.mark(stage); };

    mark(P::sample_start);

    compute_correction(fields_, neighbors_, config_.h, config_.renormalize);
    mark(P::correction_end);

    compute_weighted_stress(fields_);
    mark(P::weighted_end);

    compute_forces(fields_, neighbors_, config_.viscosity, config_.h);
    update_velocity(fields_, config_.dt);
    mark(P::forces_end);

    compute_kinematics(fields_, neighbors_, config_.h);
    mark(P::kinematics_end);

    // Energy first: its stress power uses the density before the update.
    update_energy(fields_, config_.dt);
    update_density(fields_, config_.dt);
    pipeline_.run(fields_, config_.dt); // eos > spall > strength > damage
    assemble_stress(fields_);
    mark(P::material_end);

    // Also checks whether the neighbor list is still valid
    update_positions(fields_, config_.dt, skin_);

    check_state(fields_, grid_, step);
    mark(P::sample_end);
}

// ------------------------------------------------------------
// One-time initialization
// ------------------------------------------------------------

Solver::Solver(const Model& model, Config config)
    : config_(validate_config(config)),
      materials_(model.materials()),
      fields_(model.particles().size()),
      pipeline_(fields_, materials_),
      skin_(config_.reuse ? 2 * config_.h * config_.skin : Real(0)),
      search_radius_(2 * config_.h + skin_),
      grid_(fields_.N, config_.grid_origin, search_radius_),
      order_(fields_.N),
      neighbors_(fields_.N),
      dispatch_limit_(config_.reuse ? config_.check_every : 1) {
    if (!finite(search_radius_) || search_radius_ <= 0)
        throw std::invalid_argument("invalid neighbor search radius");

    Fields& f = fields_;

    // Fill the CPU side of the initial state and copy it to the GPU
    f.position.malloc_cpu();
    f.velocity.malloc_cpu();
    f.mass.malloc_cpu();
    f.density.malloc_cpu();
    f.energy.malloc_cpu();
    f.material.malloc_cpu();
    f.id.malloc_cpu();

    for (size_t i = 0; i < f.N; ++i) {
        const Particle& p = model.particles()[i];
        const Material& material = materials_[p.material];

        f.position.cpu()[i] = p.position;
        f.velocity.cpu()[i] = p.velocity;
        f.mass.cpu()[i]     = p.mass;
        f.density.cpu()[i]  = material.density();
        f.energy.cpu()[i]   = material.initial_energy();
        f.material.cpu()[i] = p.material;
        f.id.cpu()[i]       = Index(i);
    }

    f.position.sync_gpu();
    f.velocity.sync_gpu();
    f.mass.sync_gpu();
    f.density.sync_gpu();
    f.energy.sync_gpu();
    f.material.sync_gpu();
    f.id.sync_gpu();

    // Everything else starts at zero. The states of the material models already do.
    clear(f.pressure);
    clear(f.sound_speed);
    clear(f.deviator);
    clear(f.stress);
    clear(f.failed);
    clear(f.velocity_grad);
    clear(f.error_code);
    clear(f.error_particle);
    clear(f.error_step);
    clear(f.rebuild_needed);
    clear(f.accepted_steps);

    // Initial pressure, sound speed and stress from the equation of state.
    // The kernels only run while step_active is set.
    f.step_active.malloc_cpu();
    f.step_active.cpu()[0] = 1;
    f.step_active.sync_gpu();
    pipeline_.run(f, config_.dt, Phase::eos);
    assemble_stress(f);

    // Checked here once, before the particles are sorted for the first time
    check_state(f, grid_, 0);
    throw_on_error(f);
    clear(f.step_active);
}

Solver::~Solver() = default;

} // namespace sph
