#pragma once
#include <limits.h>
#include <stddef.h>
#include <stdint.h>
#include <map>
#include <stdexcept>
#include <string>
#include "core/cuda.h"
#include "data/field.h"
#include "grid/particle_order.h"
#include "math/ints.h"
#include "math/mat3.h"
#include "math/real.h"
#include "math/sym3.h"
#include "math/vec3.h"

namespace sph {

// Names under which material models share state. Any other name works as well,
// these are the ones shown in the output.
inline constexpr const char* plastic_strain_state = "plastic_strain";
inline constexpr const char* damage_state         = "damage";

// All data of the particles and the status of the solver. The number of
// particles N is fixed. Grid, sort order and neighbors are not stored here,
// they belong to CellGrid, ParticleOrder and NeighborList.
struct Fields {
    const size_t N;

    // Particle state
    Field<Vec3>  position         {N};
    Field<Vec3>  velocity         {N};
    Field<Real>  mass             {N};
    Field<Real>  density          {N};
    Field<Real>  energy           {N};  // specific internal energy
    Field<Real>  pressure         {N};  // positive in compression, written by EOS and spall
    Field<Real>  sound_speed      {N};  // written by the EOS
    Field<Sym3>  deviator         {N};  // written by strength and damage, zero without a strength model
    Field<Sym3>  stress           {N};  // deviator - pressure * identity
    Field<Byte>  failed           {N};  // FailedFlag bits
    Field<Index> material         {N};
    Field<Index> id               {N};

    // Buffers of reorder(), one per data type and shared by all fields of that type
    Field<Real>  real_buffer      {N};
    Field<Vec3>  vec3_buffer      {N};
    Field<Sym3>  sym3_buffer      {N};
    Field<Index> index_buffer     {N};
    Field<Byte>  byte_buffer      {N};

    // State of the material models, one value per particle and sorted with them
    std::map<std::string, Field<Real>> states;

    // Results of the particle interactions, overwritten in every step
    Field<Vec3>  acceleration     {N};  // from stress and viscosity
    Field<Real>  energy_rate      {N};  // heating per mass from the viscosity, without the work of the stress
    Field<Real>  plastic_increment{N};  // written by every strength model
    Field<Mat3>  velocity_grad    {N};
    Field<Sym3>  correction       {N};
    Field<Mat3>  weighted_stress  {N};

    // Positions at the last neighbor search, to detect when a new one is needed
    Field<Vec3>  reference_pos    {N};

    // Solver status on the GPU, checked after each batch of steps
    Field<int>   rebuild_needed   {1};
    Field<int>   step_active      {1};
    Field<int>   accepted_steps   {1};

    // First error of the run, only written by check_state(). The code is 0 as
    // long as there is no error, then the other two have no meaning.
    Field<int>      error_code    {1};
    Field<Index>    error_particle{1};  // id of the particle
    Field<uint64_t> error_step    {1};

    // Allocates the GPU side of all fields
    explicit Fields(size_t n) : N(checked(n)) {
        malloc_gpu(position, velocity, mass, density, energy, pressure, sound_speed,
                   deviator, stress, failed, material, id);
        malloc_gpu(real_buffer, vec3_buffer, sym3_buffer, index_buffer, byte_buffer);
        malloc_gpu(acceleration, energy_rate, plastic_increment, velocity_grad, correction,
                   weighted_stress, reference_pos);
        malloc_gpu(rebuild_needed, step_active, accepted_steps,
                   error_code, error_particle, error_step);
    }

    Fields(const Fields&) = delete;
    Fields& operator=(const Fields&) = delete;

    // Brings all persistent particle data into a new order. Everything that is
    // not listed here is computed again before it is used.
    void reorder(const ParticleOrder& order) {
        order.apply(position,    vec3_buffer);
        order.apply(velocity,    vec3_buffer);
        order.apply(mass,        real_buffer);
        order.apply(density,     real_buffer);
        order.apply(energy,      real_buffer);
        order.apply(pressure,    real_buffer);
        order.apply(sound_speed, real_buffer);
        order.apply(deviator,    sym3_buffer);
        order.apply(stress,      sym3_buffer);
        order.apply(failed,      byte_buffer);
        order.apply(material,    index_buffer);
        order.apply(id,          index_buffer);
        for (auto& entry : states) order.apply(entry.second, real_buffer);
    }

    // Adds a state that starts at zero. Models that use the same name share it.
    Field<Real>& add_state(const std::string& name) {
        const auto [entry, created] = states.try_emplace(name, N);
        Field<Real>& values = entry->second;
        if (created) {
            values.malloc_gpu();
            SPH_CUDA(cudaMemset(values.gpu(), 0, N * sizeof(Real)));
        }
        return values;
    }

private:
    template<class... T>
    static void malloc_gpu(Field<T>&... fields) { (fields.malloc_gpu(), ...); }

    // Particles are indexed with int
    static size_t checked(size_t n) {
        if (n == 0 || n >= size_t(INT_MAX)) throw std::invalid_argument("particle count must be in [1, INT_MAX - 1]");
        return n;
    }
};

} // namespace sph
