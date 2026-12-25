#pragma once
#include <limits.h>
#include <stddef.h>
#include <stdint.h>
#include <stdexcept>
#include "core/cuda.h"
#include "data/field.h"
#include "grid/particle_order.h"
#include "math/ints.h"
#include "math/mat3.h"
#include "math/real.h"
#include "math/sym3.h"
#include "math/vec3.h"

namespace sph {

// Everything the CPU has to know after a time step. Kept together, so that one
// small copy from the GPU is enough.
struct SolverStatus {
    int      rebuild_needed = 1;  // 1 if the neighbor list is missing or outdated
    int      error_code     = 0;  // first error of the run, 0 if there is none
    Index    error_particle = 0;  // id of the particle with the error
    uint64_t error_step     = 0;  // step in which it happened
};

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

    // Kinematic boundary condition for each particle and direction: NaN means that
    // the direction is free, any other value is the velocity it is given in every step
    Field<Vec3>  prescribed_velocity{N};

    // Buffers of reorder(), one per data type and shared by all fields of that type
    Field<Real>  real_buffer      {N};
    Field<Vec3>  vec3_buffer      {N};
    Field<Sym3>  sym3_buffer      {N};
    Field<Index> index_buffer     {N};
    Field<Byte>  byte_buffer      {N};

    // Values that the material models keep, state_size per particle. First the
    // first value of all particles, then the second one, and so on.
    const int    state_size;
    Field<Real>  material_state   {N * size_t(state_size)};
    Field<Real>  state_buffer     {N * size_t(state_size)};

    // Results of the particle interactions, overwritten in every step
    Field<Vec3>  acceleration     {N};  // from stress and viscosity
    Field<Real>  energy_rate      {N};  // heating per mass from the viscosity, without the work of the stress
    Field<Real>  plastic_increment{N};  // written by every strength model
    Field<Mat3>  velocity_grad    {N};
    Field<Sym3>  correction       {N};
    Field<Mat3>  weighted_stress  {N};

    // Positions at the last neighbor search, to detect when a new one is needed
    Field<Vec3>  reference_pos    {N};

    // Written by the kernels, read by the solver at the end of each step
    Field<SolverStatus> status    {1};

    // Allocates the GPU side of all fields
    Fields(size_t n, int material_state_size) : N(checked(n)), state_size(material_state_size) {
        malloc_gpu(position, velocity, mass, density, energy, pressure, sound_speed,
                   deviator, stress, failed, material, prescribed_velocity, id);
        malloc_gpu(real_buffer, vec3_buffer, sym3_buffer, index_buffer, byte_buffer);
        malloc_gpu(acceleration, energy_rate, plastic_increment, velocity_grad, correction,
                   weighted_stress, reference_pos);
        malloc_gpu(material_state, state_buffer);
        malloc_gpu(status);
    }

    Fields(const Fields&) = delete;
    Fields& operator=(const Fields&) = delete;

    // Brings all persistent particle data into a new order. Everything that is
    // not listed here is computed again before it is used.
    void reorder(const ParticleOrder& order) {
        order.apply(position,            vec3_buffer);
        order.apply(velocity,            vec3_buffer);
        order.apply(mass,                real_buffer);
        order.apply(density,             real_buffer);
        order.apply(energy,              real_buffer);
        order.apply(pressure,            real_buffer);
        order.apply(sound_speed,         real_buffer);
        order.apply(deviator,            sym3_buffer);
        order.apply(stress,              sym3_buffer);
        order.apply(failed,              byte_buffer);
        order.apply(material,            index_buffer);
        order.apply(prescribed_velocity, vec3_buffer);
        order.apply(id,                  index_buffer);
        if (state_size > 0) order.apply(material_state, state_buffer);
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
