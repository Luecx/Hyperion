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
    if (!(c.skin >= min_skin && c.skin <= max_skin) || c.log_every < 0)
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
// Main loop
// ------------------------------------------------------------

void Solver::run(int steps) {
    if (steps < 0) throw std::invalid_argument("negative step count");

    const bool logging = config_.log_every > 0;
    if (logging) print_header();

    start_interval();
    for (int s = 1; s <= steps; ++s) {
        step();

        if (logging && (s % config_.log_every == 0 || s == steps)) {
            print_report();
            start_interval();
        }
    }
}

void Solver::step() {
    // Found out at the end of the last step. True in the first step, and in
    // every step if the list is not reused.
    const bool rebuild = fields_.status.cpu()[0].rebuild_needed;

    if (rebuild) rebuild_neighbors();
    iteration();
    synchronize();
    ++iteration_;

    // The GPU has finished, so reading the time does not wait
    ++interval_steps_;
    if (rebuild) {
        ++interval_rebuilds_;
        interval_rebuild_ms_ += timing_.elapsed(Profiling::rebuild_start, Profiling::rebuild_end);
    }
}

void Solver::synchronize() { throw_on_error(fields_); }

// ------------------------------------------------------------
// Numerical algorithm: in the order in which the kernels run.
// ------------------------------------------------------------

void Solver::rebuild_neighbors() {
    Fields& f = fields_;
    timing_.mark(Profiling::rebuild_start);

    // The grid needs particles that are sorted by the cell they are in
    order_.compute(f.position, grid_);
    f.reorder(order_);
    grid_.build(order_.sorted_keys, f.position);

    neighbors_.build(f.position, grid_, search_radius_);
    store_reference_positions(f);
    timing_.mark(Profiling::rebuild_end);
}

void Solver::iteration() {
    using P = Profiling;
    timing_.mark(P::sample_start);

    compute_correction(fields_, neighbors_, config_.h, config_.renormalize);
    timing_.mark(P::correction_end);

    compute_weighted_stress(fields_);
    timing_.mark(P::weighted_end);

    compute_forces(fields_, neighbors_, config_.viscosity, config_.h);
    update_velocity(fields_, config_.dt);
    timing_.mark(P::forces_end);

    compute_kinematics(fields_, neighbors_, config_.h);
    timing_.mark(P::kinematics_end);

    // Energy first: its stress power uses the density before the update.
    update_energy(fields_, config_.dt);
    update_density(fields_, config_.dt);
    pipeline_.run(fields_, config_.dt); // eos > spall > strength > damage
    assemble_stress(fields_);
    timing_.mark(P::material_end);

    // Also checks whether the neighbor list is still valid
    update_positions(fields_, config_.dt, skin_);

    check_state(fields_, grid_, iteration_ + 1);
    timing_.mark(P::sample_end);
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
      neighbors_(fields_.N) {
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

    // No error, and the neighbor list has to be built in the first step
    f.status.malloc_cpu();
    f.status.cpu()[0] = SolverStatus{};
    f.status.sync_gpu();

    // Initial pressure, sound speed and stress from the equation of state
    pipeline_.run(f, config_.dt, Phase::eos);
    assemble_stress(f);

    // Checked here once, before the particles are sorted for the first time
    check_state(f, grid_, 0);
    synchronize();
}

Solver::~Solver() = default;

} // namespace sph
