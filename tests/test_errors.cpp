#include "materials/update.h"
#include "solver/check_state.h"
#include "solver/integration.h"
#include "solver/solver.h"
#include "sph/forces.h"
#include "sph/interactions.h"
#include <functional>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

using namespace sph;

// Triggers every error on purpose. check_state() is the only place that looks
// for errors, so each invalid value has to reach it as NaN, infinity or a
// density that is not positive.

constexpr Real infinite = std::numeric_limits<Real>::infinity();

void require(bool ok, const std::string& message) {
    if (!ok) throw std::runtime_error(message);
}

template<class T>
void set(Field<T>& field, const T& value) {
    field.malloc_cpu();
    for (size_t i = 0; i < field.size(); ++i) field.cpu()[i] = value;
    field.sync_gpu();
}

template<class T>
void set_first(Field<T>& field, const T& value) {
    field.sync_cpu();
    field.cpu()[0] = value;
    field.sync_gpu();
}

// Message of the first error, empty if there is none
std::string read_error(Fields& f) {
    try { throw_on_error(f); } catch (const std::runtime_error& e) { return e.what(); }
    return "";
}

// Expected reasons, the last part of the message
const std::string none         = "";
const std::string velocity     = "nonfinite velocity";
const std::string energy       = "nonfinite energy";
const std::string density      = "nonpositive or nonfinite density";
const std::string stress       = "nonfinite stress (equation of state, strength or damage model)";
const std::string position     = "nonfinite position";
const std::string outside_grid = "position outside the grid";

// Whole message for particle 7, which is the id of both particles in Pair
std::string message(int step, const std::string& reason) {
    return reason.empty() ? "" : "step " + std::to_string(step) + ", particle 7: " + reason;
}

// ------------------------------------------------------------
// Two neighboring particles that go through one step of the solver
// ------------------------------------------------------------

// Places between the kernels where a test can change a value
enum class Stage { start, correction, forces, kinematics, density };

// Place in the material state of a metal, which has the strength model first
enum class StateValue { plastic_strain, damage };

using Change = std::function<void(Fields&, Stage)>;

struct Pair {
    static constexpr Real h  = 1;
    static constexpr Real dt = Real(0.01);

    Fields          f;
    CellGrid        grid{2, {}, 2 * h};
    ParticleOrder   order{2};
    NeighborList    list{2};
    Field<Material> materials{1};

    explicit Pair(const Material& material) : f(2, material.state_size()) {
        set(materials, material);
        set(f.position, Vec3{});
        set_first(f.position, {Real(0.5), 0, 0});
        set(f.velocity, Vec3{});
        set(f.prescribed_velocity, Vec3{nan_real, nan_real, nan_real});
        set(f.mass, Real(1));
        set(f.density, material.density());
        set(f.pressure, Real(0));
        set(f.sound_speed, Real(0));
        set(f.deviator, Sym3{});
        set(f.stress, Sym3{});
        set(f.velocity_grad, Mat3{});
        set(f.plastic_increment, Real(0));
        set(f.failed, Byte(0));
        set(f.material, Index(0));
        set(f.id, Index(7));
        set(f.status, SolverStatus{});
        init_materials(f, materials);

        order.compute(f.position, grid);
        f.reorder(order);
        grid.build(order.sorted_keys, f.position);
        list.build(f.position, grid, 2 * h);
        store_reference_positions(f);
    }

    // Same order of kernels as in Solver::iteration()
    std::string step(const Change& change) {
        change(f, Stage::start);
        compute_correction(f, list, h, true);
        change(f, Stage::correction);
        compute_weighted_stress(f);
        compute_forces(f, list, {1, 2}, h);
        change(f, Stage::forces);
        update_velocity(f, dt);
        compute_kinematics(f, list, h);
        change(f, Stage::kinematics);
        update_energy(f, dt);
        update_density(f, dt);
        change(f, Stage::density);
        update_materials(f, materials, dt);
        assemble_stress(f);
        update_positions(f, dt, 1);
        check_state(f, grid, 5);
        return read_error(f);
    }
};

void expect(const std::string& name, const Material& material, const std::string& reason, const Change& change) {
    Pair pair(material);
    const std::string error = pair.step(change);
    require(error == message(5, reason), name + ": expected \"" + message(5, reason) + "\", got \"" + error + "\"");
}

// Changes the first particle at one stage
template<class T>
Change at(Stage stage, Field<T> Fields::*field, T value) {
    return [=](Fields& f, Stage now) { if (now == stage) set_first(f.*field, value); };
}

Change at(Stage stage, StateValue state, Real value) {
    return [=](Fields& f, Stage now) {
        if (now != stage) return;
        f.material_state.sync_cpu();
        f.material_state.cpu()[size_t(state) * f.N] = value;
        f.material_state.sync_gpu();
    };
}

Change both(Change a, Change b) {
    return [=](Fields& f, Stage now) { a(f, now); b(f, now); };
}

// Lets the two particles move towards each other, so that viscosity acts
void approach(Fields& f) {
    f.position.sync_cpu();
    const Real side = f.position.cpu()[0].x() > f.position.cpu()[1].x() ? Real(1) : Real(-1);
    f.velocity.malloc_cpu();
    f.velocity.cpu()[0] = {-side * Real(0.01), 0, 0};
    f.velocity.cpu()[1] = {side * Real(0.01), 0, 0};
    f.velocity.sync_gpu();
}

// ------------------------------------------------------------

// Every quantity on its own, with each kind of invalid value
void test_check_state() {
    const Material fluid = Material(1).add(LinearEos{1});
    const Sym3 unit = Sym3::identity();
    struct Case { std::string reason; std::function<void(Fields&)> change; };
    std::vector<Case> cases = {
        {none,         [](Fields&) {}},
        {density,      [](Fields& f) { set_first(f.density, Real(0)); }},
        {density,      [](Fields& f) { set_first(f.density, Real(-1)); }},
        {outside_grid, [](Fields& f) { set_first(f.position, {Real(1e30), 0, 0}); }},
    };
    for (Real bad : {nan_real, infinite, -infinite}) {
        cases.push_back({velocity, [=](Fields& f) { set_first(f.velocity, {0, 0, bad}); }});
        cases.push_back({energy,   [=](Fields& f) { set_first(f.energy, bad); }});
        cases.push_back({density,  [=](Fields& f) { set_first(f.density, bad); }});
        cases.push_back({stress,   [=](Fields& f) { set_first(f.stress, unit * bad); }});
        cases.push_back({position, [=](Fields& f) { set_first(f.position, {0, bad, 0}); }});
    }
    for (const Case& c : cases) {
        Pair pair(fluid);
        c.change(pair.f);

        check_state(pair.f, pair.grid, 3);
        require(read_error(pair.f) == message(3, c.reason), "check_state misses: " + c.reason);
        if (c.reason.empty()) continue;

        // A later error must not replace the first one
        set_first(pair.f.velocity, {nan_real, 0, 0});
        check_state(pair.f, pair.grid, 4);
        require(read_error(pair.f) == message(3, c.reason), "first error overwritten");
    }
}

// Invalid values inside a step, which have to reach the state that is checked
void test_step() {
    const Gruneisen eos{2, Real(1.2), 0, 0, Real(1.5), 0, 0};
    JohnsonCook strength{};
    strength.shear = 10; strength.A = 1; strength.B = 2; strength.n = Real(0.5); strength.C = Real(0.02);
    strength.m = 1; strength.reference_rate = 1; strength.thermal = {2, 1000, 300};
    JohnsonCookDamage damage{};
    damage.D1 = 1; damage.D2 = 1; damage.D3 = -1; damage.reference_rate = 1; damage.thermal = strength.thermal;
    JohnsonCookDamage brittle = damage;
    brittle.D1 = Real(1e-6); brittle.D2 = 0;

    const Material fluid   = Material(1).add(eos).add(SpallCutoff{-1});
    const Material linear  = Material(1).add(LinearEos{1}).add(SpallCutoff{-1});
    const Material elastic = Material(1).add(LinearEos{1}).add(LinearElastic{1});
    const Material metal   = Material(1).add(eos).add(SpallCutoff{-1}).add(strength).add(damage);
    const Material glass   = Material(1).add(eos).add(SpallCutoff{-1}).add(strength).add(brittle);

    const Real big  = max_real;
    const Real tiny = std::numeric_limits<Real>::min() / 1000; // mass / density is infinite
    const Change nothing = [](Fields&, Stage) {};
    const Sym3 nan_sym = Sym3::identity() * nan_real;
    Mat3 shear{}, expansion{};
    shear(0, 1) = shear(1, 0) = 100;
    expansion(0, 0) = 200000;

    for (const Material& m : {fluid, linear, elastic, metal, glass}) {
        expect("valid step", m, none, nothing);

        // Gradient correction, acceleration and velocity
        expect("correction matrix",   m, velocity, at(Stage::start, &Fields::density, tiny));
        expect("correction",          m, velocity, at(Stage::correction, &Fields::correction, nan_sym));
        expect("acceleration",        m, velocity, at(Stage::forces, &Fields::acceleration, Vec3{0, nan_real, 0}));
        expect("velocity overflow",   m, velocity, at(Stage::forces, &Fields::acceleration, Vec3{infinite, 0, 0}));

        // A boundary condition in x must not hide an error in the free directions
        expect("free direction",      m, velocity, both(
            at(Stage::start, &Fields::prescribed_velocity, Vec3{0, nan_real, nan_real}),
            at(Stage::forces, &Fields::acceleration, Vec3{0, nan_real, 0})));
        // Without a free direction the next quantity that uses the value shows it
        const Change clamped = [](Fields& f, Stage now) { if (now == Stage::start) set(f.prescribed_velocity, Vec3{}); };
        expect("clamped, correction", m, energy,   both(clamped, at(Stage::correction, &Fields::correction, nan_sym)));
        expect("clamped, stress",     m, energy,   both(clamped, at(Stage::correction, &Fields::stress, nan_sym)));
        expect("clamped, position",   m, energy,   both(clamped, at(Stage::correction, &Fields::position, Vec3{nan_real, 0, 0})));

        // Invalid input of the forces
        expect("position NaN",        m, velocity, at(Stage::correction, &Fields::position, Vec3{nan_real, 0, 0}));
        expect("stress NaN",          m, velocity, at(Stage::correction, &Fields::stress, nan_sym));
        expect("sound speed NaN",     m, velocity, both(at(Stage::correction, &Fields::sound_speed, nan_real),
            [](Fields& f, Stage now) { if (now == Stage::start) approach(f); }));

        // Energy and density
        expect("velocity gradient",   m, energy,   at(Stage::kinematics, &Fields::velocity_grad, shear * nan_real));
        expect("viscous heating",     m, energy,   at(Stage::kinematics, &Fields::energy_rate, infinite));
        expect("density becomes zero", m, density, at(Stage::kinematics, &Fields::velocity_grad, expansion));
        expect("density overflow",    m, density,  at(Stage::kinematics, &Fields::velocity_grad, expansion * -1));
        expect("density in the EOS",  m, density,  at(Stage::density, &Fields::density, Real(-1)));

        // Position
        expect("position overflow",   m, position, at(Stage::density, &Fields::position, Vec3{infinite, 0, 0}));
        expect("outside the grid",    m, outside_grid, at(Stage::density, &Fields::velocity, Vec3{Real(1e20), 0, 0}));
    }

    // Equations of state. With the spall flag set, negative pressure is removed,
    // but NaN has to stay. A particle that has failed keeps its pressure, so an
    // invalid one must not be hidden either.
    for (Byte flag : {Byte(0), Byte(failed_spall), Byte(failed_damage)}) {
        const Change flagged = at(Stage::start, &Fields::failed, flag);
        for (const Material& m : {fluid, metal}) {
            expect("compression pole",    m, stress, both(flagged, at(Stage::density, &Fields::density, Real(100))));
            expect("EOS pressure -inf",   m, stress, both(flagged, at(Stage::density, &Fields::energy, -big)));
            expect("EOS pressure +inf",   m, stress, both(flagged, at(Stage::density, &Fields::energy, big)));
        }
        expect("linear pressure", linear, stress, both(flagged, both(
            at(Stage::density, &Fields::pressure, -big), at(Stage::density, &Fields::velocity_grad, expansion * (big / 200000)))));
        expect("linear pressure NaN", linear, stress, both(flagged, at(Stage::density, &Fields::pressure, nan_real)));
    }

    // Strength
    expect("elastic stress", elastic, stress, at(Stage::density, &Fields::deviator, nan_sym));
    for (const Material& m : {metal, glass}) {
        expect("old deviator",            m, stress, at(Stage::density, &Fields::deviator, nan_sym));
        expect("trial stress",            m, stress, at(Stage::density, &Fields::velocity_grad, shear * big));
        expect("negative plastic strain", m, stress, at(Stage::density, StateValue::plastic_strain, -1));
        expect("plastic strain NaN",      m, stress, at(Stage::density, StateValue::plastic_strain, nan_real));
        expect("plastic strain infinite", m, stress, at(Stage::density, StateValue::plastic_strain, infinite));

        // Damage, without and with plastic flow in this step
        for (Real d : {Real(-1), nan_real, infinite}) {
            expect("damage",              m, stress, at(Stage::density, StateValue::damage, d));
            expect("damage with flow",    m, stress, both(
                at(Stage::density, StateValue::damage, d), at(Stage::density, &Fields::velocity_grad, shear)));
        }
    }

    // Flow stress overflows during the return mapping. Without the NaN the
    // brittle material would fail completely and set the stress to zero.
    JohnsonCook overflow = strength;
    overflow.B = big;
    expect("flow stress", Material(1).add(eos).add(overflow).add(brittle), stress, both(
        at(Stage::density, StateValue::plastic_strain, Real(100)), at(Stage::density, &Fields::velocity_grad, shear)));

    // Molten material flows without stress, where the fracture strain with D3 != 0
    // is not defined
    expect("damage after melting", metal, stress, both(
        at(Stage::density, &Fields::energy, Real(2000)), at(Stage::density, &Fields::velocity_grad, shear)));
    expect("melting without D3", glass, none, both(
        at(Stage::density, &Fields::energy, Real(2000)), at(Stage::density, &Fields::velocity_grad, shear)));

    // Finite pressure and deviator whose sum is too large
    expect("stress overflow", elastic, stress, both(
        at(Stage::density, &Fields::pressure, big), at(Stage::density, &Fields::deviator, Sym3{-big, big / 2, big / 2, 0, 0, 0})));
}

// ------------------------------------------------------------
// Messages of the whole solver
// ------------------------------------------------------------

std::string message_of(const Model& model, const Config& config, int steps) {
    try {
        Solver solver(model, config);
        solver.run(steps);
    } catch (const std::exception& e) {
        return e.what();
    }
    return "";
}

void test_messages() {
    Config config;
    config.h         = 1;
    config.dt        = 1;
    config.log_every = 0;

    // Same width as in the constructor of the solver
    const Real edge = cell_bias * (2 * config.h + 2 * config.h * config.skin);

    // Invalid from the beginning
    Model outside;
    outside.add_material(Material(1).add(LinearEos{1}));
    outside.add_particle({{0, 0, 0}, {}, 1, 0});
    outside.add_particle({{2 * edge, 0, 0}, {}, 1, 0});
    require(message_of(outside, config, 1) == "step 0, particle 1: position outside the grid", "initial position");

    Model hot;
    hot.add_material(Material(1).add(Gruneisen{1, 1, 0, 0, max_real, 0, max_real}));
    hot.add_particle({{0, 0, 0}, {}, 1, 0});
    require(message_of(hot, config, 1).find("step 0, particle 0: nonfinite stress") == 0, "initial stress");

    // Leaves the grid in the third step, with and without a buffered neighbor list
    for (bool reuse : {true, false}) {
        config.reuse = reuse;
        const Real limit = reuse ? edge : cell_bias * 2 * config.h;
        Model leaving;
        leaving.add_material(Material(1).add(LinearEos{1}));
        leaving.add_particle({{0, 0, 0}, {}, 1, 0});
        leaving.add_particle({{limit - 1000, 0, 0}, {400, 0, 0}, 1, 0});
        require(message_of(leaving, config, 2).empty(), "error before the particle has left");
        require(message_of(leaving, config, 20) == "step 3, particle 1: position outside the grid", "leaving the grid");
    }
}

int main() try {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices) {
        std::cout << "SKIP: no CUDA device\n";
        return 77;
    }

    test_check_state();
    test_step();
    test_messages();
    std::cout << "PASS: central error check, invalid values in every kernel, error messages\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
