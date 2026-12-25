// FIELDS
//
//   symbol  field                meaning                            kept?
//   ------  -------------------  ---------------------------------  --------
//   x       position             position                           yes
//   v       velocity             velocity                           yes
//   vp      prescribed_velocity  given velocity, NaN if free        yes
//   m       mass                 mass, never changes                yes
//   rho     density              density                            yes
//   e       energy               internal energy per mass           yes
//   p       pressure             pressure, positive in compression  yes
//   c       sound_speed          speed of sound                     yes
//   s       deviator             stress without pressure            yes
//   sigma   stress               total stress                       yes
//   eps     material_state       plastic strain                     yes
//   D       material_state       damage, from 0 to 1                yes
//   failed  failed               material has failed                yes
//   B       correction           correction of the kernel gradient  computed
//   S       weighted_stress      stress prepared for the forces     computed
//   a       acceleration         acceleration                       computed
//   q       energy_rate          heat from viscosity                computed
//   L       velocity_grad        velocity gradient                  computed
//   deps    plastic_increment    plastic strain of this step        computed
//
//
// ONE TIME STEP                             (*) loop over the neighbors j
//
//   Neighbors (*)
//       |     Finds all particles close enough to interact. The list includes
//       |     a small margin, so it stays valid for several steps. It is only
//       |     built again once a particle has moved too far.
//       |
//       |  neighbor list
//       v
//   Correction (*)
//       |     B = [ sum_j m_j/rho_i (x_j - x_i) gradW ]^-1
//       |
//       |     SPH computes derivatives as sums over the neighbors. At a surface
//       |     half of them are missing, so the result is wrong there. The sum in
//       |     brackets measures this error: it is the identity if everything is
//       |     fine. Multiplying a derivative by its damped inverse B repairs it.
//       |     Without enough neighbors B goes to zero instead of growing very
//       |     large.
//       |
//       |  B
//       v
//   Weighted stress
//       |     S = sigma B / rho^2
//       |
//       |     The part of the force that depends on one particle only. It is
//       |     computed once per particle here, instead of once for every pair
//       |     in the force loop. It has no physical meaning of its own.
//       |
//       |  S
//       v
//   Forces (*)
//       |     a = sum_j m_j (S_i + S_j - Pi) gradW
//       |     q = sum_j m_j/2 Pi (v_i - v_j) . gradW
//       |
//       |     Balance of momentum: differences in stress accelerate the
//       |     material. Particles push each other apart under pressure and pull
//       |     together under tension. Pi is the artificial viscosity, a friction
//       |     between approaching particles that keeps shocks stable. The motion
//       |     it takes away returns as heat q.
//       |
//       |  a, q
//       v
//   Velocity
//       |     v = v + dt a
//       |     v = vp in directions where vp is given
//       |
//       |     Newton's law: the acceleration changes the velocity. A direction
//       |     with a boundary condition does not react to forces, it keeps the
//       |     velocity vp. With vp = 0 the particle stays in place, which gives
//       |     a clamped edge, a wall or a plane of symmetry.
//       |
//       |  v
//       v
//   Kinematics (*)
//       |     L = [ sum_j m_j/rho_i (v_j - v_i) gradW ] B
//       |
//       |     How the velocity changes in space, and thus how the material
//       |     deforms. L contains three things: the change of volume (its trace),
//       |     the change of shape and the rotation. All following steps up to the
//       |     total stress work on each particle alone.
//       |
//       |  L
//       v
//   Energy
//       |     e = e + dt (sigma : L / rho + q)
//       |
//       |     Balance of energy: the work done by the stress while the material
//       |     deforms, plus the heat from viscosity.
//       |
//       |  e
//       v
//   Density
//       |     rho = rho exp(-dt tr L)
//       |
//       |     Balance of mass: compression raises the density, expansion lowers
//       |     it. The exponential keeps it positive.
//       |
//       |  rho
//       v
//   Material
//       |     Turns the deformation into stress. Pressure (change of volume) and
//       |     deviator (change of shape) are computed separately. A material only
//       |     runs the models it uses.
//       |
//       +-- Equation of state    p, c = f(rho, e)
//       |                        Pressure from density and energy.
//       |
//       +-- Spall                p below the limit: failed
//       |                        The material tears under strong tension. After
//       |                        that it can only be compressed, not pulled.
//       |
//       +-- Strength             s = elastic step with L, limited by the yield stress
//       |                        Resistance against a change of shape. Whatever
//       |                        exceeds the yield stress becomes permanent
//       |                        deformation: deps, added up in eps.
//       |
//       +-- Damage               D = D + deps / fracture strain
//       |                        Plastic deformation uses up the material. At
//       |                        D = 1 it has failed and s stays zero.
//       |
//       |  p, c, s, eps, deps, D, failed
//       v
//   Total stress
//       |     sigma = s - p I
//       |
//       |     Puts both parts together again. Forces and energy use this stress
//       |     in the next time step.
//       |
//       |  sigma
//       v
//   Position
//       |     x = x + dt v
//       |
//       |     Uses the new velocity, which makes the time integration more
//       |     stable. Also checks whether the neighbor list is still valid.
//       |
//       |  x
//       v
//   Check
//       |     All values finite, rho > 0, x inside the grid? If not, the
//       |     simulation stops with an error message.
//       |
//       +--> next time step

#include "solver/solver.h"
#include "math/finite.h"
#include "solver/check_state.h"
#include "solver/integration.h"
#include "sph/forces.h"
#include "sph/interactions.h"
#include <algorithm>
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

// Every particle gets as many values as the largest material needs
int max_state_size(const std::vector<Material>& materials) {
    int size = 0;
    for (const Material& m : materials) size = std::max(size, m.state_size());
    return size;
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
    update_materials(fields_, materials_, config_.dt);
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
      materials_(model.materials().size()),
      fields_(model.particles().size(), max_state_size(model.materials())),
      skin_(config_.reuse ? 2 * config_.h * config_.skin : Real(0)),
      search_radius_(2 * config_.h + skin_),
      grid_(fields_.N, config_.grid_origin, search_radius_),
      order_(fields_.N),
      neighbors_(fields_.N) {
    if (!finite(search_radius_) || search_radius_ <= 0)
        throw std::invalid_argument("invalid neighbor search radius");

    Fields& f = fields_;

    materials_.malloc_cpu();
    std::copy(model.materials().begin(), model.materials().end(), materials_.cpu());
    materials_.sync_gpu();

    // Fill the CPU side of the initial state and copy it to the GPU
    f.position.malloc_cpu();
    f.velocity.malloc_cpu();
    f.prescribed_velocity.malloc_cpu();
    f.mass.malloc_cpu();
    f.density.malloc_cpu();
    f.material.malloc_cpu();
    f.id.malloc_cpu();

    for (size_t i = 0; i < f.N; ++i) {
        const Particle& p = model.particles()[i];

        f.position.cpu()[i] = p.position;
        f.velocity.cpu()[i] = p.velocity;
        f.prescribed_velocity.cpu()[i] = p.prescribed_velocity;
        f.mass.cpu()[i]     = p.mass;
        f.density.cpu()[i]  = materials_.cpu()[p.material].density();
        f.material.cpu()[i] = p.material;
        f.id.cpu()[i]       = Index(i);

        // The boundary conditions already hold at the start
        prescribe(f.velocity.cpu()[i], p.prescribed_velocity);
    }

    f.position.sync_gpu();
    f.velocity.sync_gpu();
    f.prescribed_velocity.sync_gpu();
    f.mass.sync_gpu();
    f.density.sync_gpu();
    f.material.sync_gpu();
    f.id.sync_gpu();

    // Everything else starts at zero. The material models set their start values themselves.
    clear(f.pressure);
    clear(f.sound_speed);
    clear(f.deviator);
    clear(f.stress);
    clear(f.failed);
    clear(f.plastic_increment);
    clear(f.energy);
    if (f.state_size > 0) clear(f.material_state);
    clear(f.velocity_grad);

    // No error, and the neighbor list has to be built in the first step
    f.status.malloc_cpu();
    f.status.cpu()[0] = SolverStatus{};
    f.status.sync_gpu();

    // Energy, pressure, sound speed and state at the start, then the stress
    init_materials(f, materials_);
    assemble_stress(f);

    // Checked here once, before the particles are sorted for the first time
    check_state(f, grid_, 0);
    synchronize();
}

Solver::~Solver() = default;

} // namespace sph
