#include "solver/solver.hpp"
#include "kernels/kernels.hpp"
#include "io/trace_csv.hpp"
#include <algorithm>
#include <cstdlib>
#include <cerrno>

namespace sph {

namespace {

Config validate_config(Config c) {
    if (!finite(c.h) || !finite(c.dt) || c.h <= 0 || c.dt <= 0 || !finite(c.grid_origin) ||
        !finite(c.viscosity.alpha) || !finite(c.viscosity.beta) || c.viscosity.alpha < 0 || c.viscosity.beta < 0)
        throw std::invalid_argument("invalid simulation configuration");
    return c;
}

int env_integer(const char* name, int fallback, int minimum, int maximum) {
    const char* text = std::getenv(name);
    if (!text) return fallback;
    char* end = nullptr;
    errno = 0;
    long value = std::strtol(text, &end, 10);
    if (errno || end == text || *end || value < minimum || value > maximum)
        throw std::invalid_argument(std::string("invalid setting: ") + name);
    return int(value);
}

Real env_skin() {
    const char* text = std::getenv("SPH_SKIN");
    if (!text) return Real(0.1);
    char* end = nullptr;
    errno = 0;
    double value = std::strtod(text, &end);
    if (errno || end == text || *end || !std::isfinite(value) || value < 0.001 || value > 1)
        throw std::invalid_argument("SPH_SKIN must lie in [0.001, 1]");
    return Real(value);
}

template<class T>
void upload(Field<T>& field, const std::vector<T>& values) {
    if (values.size() != field.size()) throw std::invalid_argument("field size mismatch");
    SPH_CUDA(cudaMemcpy(field.data(), values.data(), values.size() * sizeof(T), cudaMemcpyHostToDevice));
}

} // namespace

// ------------------------------------------------------------
// Numerical algorithm: in the order in which the kernels run.
// ------------------------------------------------------------

void Solver::rebuild_neighbors() {
    compute_keys(fields_, search_radius_, config_.grid_origin);
    sort_particles(fields_);
    if (trace_particle_ >= 0) find_trace_index(fields_,Index(trace_particle_));
    build_grid(fields_, search_radius_, config_.grid_origin);

    count_neighbors(fields_, search_radius_);
    scan_neighbor_counts(fields_, cache_gradients_);
    build_neighbors(fields_, search_radius_);
    store_reference_positions(fields_);
}

void Solver::iteration(bool profile) {
    using P = Profiling;
    auto mark = [&](P::Stage stage) { if (profile) timing_.mark(stage); };

    mark(P::sample_start);

    compute_correction(fields_, config_.h, renormalize_, cache_gradients_, profile);
    mark(P::correction_end);

    compute_weighted_stress(fields_);
    mark(P::weighted_end);

    compute_momentum(fields_, config_.h, cache_gradients_);
    if (config_.viscosity.enabled())
        add_viscosity(fields_, config_.viscosity, config_.h, cache_gradients_);
    update_velocity(fields_, config_.dt);
    mark(P::momentum_end);

    compute_kinematics(fields_, config_.h, cache_gradients_);
    mark(P::kinematics_end);
    if (trace_particle_ >= 0) {
        compute_density_sum(fields_,config_.h);
        trace_before(fields_,config_.h,renormalize_);
    }

    // Energy first: its stress power uses the density before the update.
    update_energy(fields_, config_.dt);
    update_density(fields_, config_.dt);
    pipeline_.run(fields_, config_.dt); // eos > spall > strength > damage
    assemble_stress(fields_);
    mark(P::material_end);

    // Fuses the position update and neighbor validity check.
    update_positions(fields_, config_.dt, search_radius_, config_.grid_origin, skin_);
    mark(P::sample_end);
    if (trace_particle_ >= 0) trace_after(fields_);
}

// ------------------------------------------------------------
// One-time initialization
// ------------------------------------------------------------

Solver::Solver(const Model& model, Config config)
    : config_(validate_config(config)),
      materials_(model.materials()),
      fields_(model.particles().size()),
      pipeline_(fields_, materials_),
      reuse_(env_integer("SPH_REUSE", 1, 0, 1) != 0),
      cache_gradients_(env_integer("SPH_CACHE_GRADIENT", 0, 0, 1) != 0),
      renormalize_(env_integer("SPH_RENORMALIZE", 1, 0, 1) != 0),
      skin_(reuse_ ? 2 * config_.h * env_skin() : Real(0)),
      search_radius_(2 * config_.h + skin_),
      dispatch_limit_(reuse_ ? env_integer("SPH_CHECK_EVERY", 64, 1, 1024) : 1),
      log_every_(env_integer("SPH_LOG_EVERY", 100, 0, std::numeric_limits<int>::max())),
      trace_particle_(env_integer("SPH_TRACE_PARTICLE", -1, -1, std::numeric_limits<int>::max())) {
    if (trace_particle_ >= 0) {
        if (size_t(trace_particle_) >= fields_.N)
            throw std::invalid_argument("SPH_TRACE_PARTICLE outside internal particle ID range");
        const char* path = std::getenv("SPH_TRACE_FILE");
        trace_file_.open(path && *path ? path : "particle_trace.csv");
        if (!trace_file_) throw std::runtime_error("could not open trace CSV");
        trace_csv_header(trace_file_);
        fields_.density_sum.resize_discard(fields_.N);
        fields_.trace_index.resize_discard(1);
        fields_.trace_records.resize_discard(dispatch_limit_);
        trace_host_.resize(dispatch_limit_);
    }
    if (!finite(search_radius_) || search_radius_ <= 0)
        throw std::invalid_argument("invalid neighbor search radius");

    // The three CUB algorithms never run concurrently.
    fields_.temporary.resize_discard(std::max({
        sorting_workspace(fields_), grid_workspace(fields_), neighbors_workspace(fields_)
    }));

    std::vector<Vec3> position, velocity;
    std::vector<Real> mass, density, energy;
    std::vector<Index> material, id;
    for (const Particle& p : model.particles()) {
        CellCoord coord{};
        if (!cell_coordinate(p.position, config_.grid_origin, search_radius_, coord))
            throw std::invalid_argument("initial particle outside Morton coordinate range");
        id.push_back(Index(position.size()));
        position.push_back(p.position);
        velocity.push_back(p.velocity);
        mass.push_back(p.mass);
        const auto& mat = materials_[p.material];
        density.push_back(mat.density());
        energy.push_back(mat.initial_energy());
        material.push_back(p.material);
    }
    upload(fields_.position, position);
    upload(fields_.velocity, velocity);
    upload(fields_.mass, mass);
    upload(fields_.density, density);
    upload(fields_.id, id);
    upload(fields_.material, material);

    upload(fields_.energy, energy);
    // Registered model state is already zero.
    SPH_CUDA(cudaMemset(fields_.pressure.data(), 0, fields_.N * sizeof(Real)));
    SPH_CUDA(cudaMemset(fields_.sound_speed.data(), 0, fields_.N * sizeof(Real)));
    SPH_CUDA(cudaMemset(fields_.deviator.data(), 0, fields_.N * sizeof(Sym3)));
    SPH_CUDA(cudaMemset(fields_.stress.data(), 0, fields_.N * sizeof(Sym3)));
    SPH_CUDA(cudaMemset(fields_.failed.data(), 0, fields_.N * sizeof(Byte)));
    SPH_CUDA(cudaMemset(fields_.velocity_grad.data(), 0, fields_.N * sizeof(Mat3)));
    SPH_CUDA(cudaMemset(fields_.error.data(), 0, sizeof(int)));
    SPH_CUDA(cudaMemset(fields_.first_failure.data(), 0, sizeof(FailureRecord)));
    SPH_CUDA(cudaMemset(fields_.rebuild_needed.data(), 0, sizeof(int)));
    SPH_CUDA(cudaMemset(fields_.step_active.data(), 0, sizeof(int)));
    SPH_CUDA(cudaMemset(fields_.accepted_steps.data(), 0, sizeof(int)));
    SPH_CUDA(cudaMemset(fields_.correction_errors.data(), 0, sizeof(int)));

    // Initial pressure, sound speed and stress from the EOS steps at rest.
    const int active = 1;
    SPH_CUDA(cudaMemcpy(fields_.step_active.data(), &active, sizeof(int), cudaMemcpyHostToDevice));
    pipeline_.run(fields_, config_.dt, Phase::eos);
    assemble_stress(fields_);
    check_errors();
    SPH_CUDA(cudaMemset(fields_.step_active.data(), 0, sizeof(int)));
}

Solver::~Solver() = default;

} // namespace sph
