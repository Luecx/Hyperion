#pragma once
#include "core/function.h"
#include "math/ints.h"
#include "math/mat3.h"
#include "math/real.h"
#include "math/sym3.h"

namespace sph {

// Everything a material model can see of one particle. The references point
// directly into the fields, so writing to them changes the particle. Models of
// one material exchange their results here.
struct MaterialPoint {
    // Given by the solver
    const Mat3& velocity_grad;
    const Real& density;
    const Real  reference_density;
    const Real  dt;

    // Set by init(), afterwards updated by the solver
    Real& energy;

    // Results of the models
    Real& pressure;           // positive in compression
    Real& sound_speed;
    Sym3& deviator;
    Real& plastic_increment;  // plastic strain of this step
    Byte& failed;             // FailedFlag bits
};

// Values that a model keeps for one particle from step to step: state[0],
// state[1], ... The values of all particles are stored one after another, first
// all state[0], then all state[1], hence the stride.
struct State {
    Real* first;
    int   stride;

    SPH_HD Real& operator[](int k) const { return first[k * stride]; }

    // The state behind the first k values, belongs to the next model
    SPH_HD State skip(int k) const { return {first + k * stride, stride}; }
};

} // namespace sph
