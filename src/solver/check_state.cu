#include "solver/check_state.h"
#include "math/finite.h"
#include <stdexcept>
#include <string>

namespace sph {

namespace {

// What can be wrong with a particle. The GPU stores it as a plain number.
enum class ErrorCode : int { none, velocity, energy, density, stress, position, outside_grid };

const char* describe(ErrorCode code) {
    switch (code) {
        case ErrorCode::none:         return "no error";
        case ErrorCode::velocity:     return "nonfinite velocity";
        case ErrorCode::energy:       return "nonfinite energy";
        case ErrorCode::density:      return "nonpositive or nonfinite density";
        case ErrorCode::stress:       return "nonfinite stress (equation of state, strength or damage model)";
        case ErrorCode::position:     return "nonfinite position";
        case ErrorCode::outside_grid: return "position outside the grid";
    }
    return "unknown error";
}

} // namespace

// Checks the state of each particle at the end of a time step.
//
// The density has to be positive, the position has to lie inside the grid, and
// all values have to be finite. An invalid value spreads to the other ones, so
// they are checked in the order in which the step computes them. The first
// invalid one is closest to the cause.
//
// in:  velocity        velocity of each particle
//      energy          internal energy per mass
//      density         density
//      stress          total stress, contains the results of all material models
//      position        position
//      id              number of the particle for the error message
//      grid            only used to check that the position has a valid cell
//      step            number of the step for the error message, 0 for the initial state
//      step_active     0 if the neighbor list is outdated, then nothing is done
// out: error_code      ErrorCode of the first error of the run
//      error_particle  id of that particle
//      error_step      step in which it happened
//
// If there is an error already, all three stay as they are.
__global__ void check_state_kernel(
    const Field<Vec3>     velocity,
    const Field<Real>     energy,
    const Field<Real>     density,
    const Field<Sym3>     stress,
    const Field<Vec3>     position,
    const Field<Index>    id,
    const CellGrid        grid,
    const uint64_t        step,
    const Field<int>      step_active,
          Field<int>      error_code,
          Field<Index>    error_particle,
          Field<uint64_t> error_step) {

    const int i = thread_index();
    if (i >= int(position.size()) || !*step_active.gpu()) return;

    const Real rho = density.gpu()[i];
    const Vec3 x   = position.gpu()[i];

    ErrorCode code = ErrorCode::none;
    if      (!finite(velocity.gpu()[i]))  code = ErrorCode::velocity;
    else if (!finite(energy.gpu()[i]))    code = ErrorCode::energy;
    else if (!finite(rho) || rho <= 0)    code = ErrorCode::density;
    else if (!finite(stress.gpu()[i]))    code = ErrorCode::stress;
    else if (!finite(x))                  code = ErrorCode::position;
    else if (!grid.cell_of(x).valid())    code = ErrorCode::outside_grid;

    if (code == ErrorCode::none) return;

    // If several threads get here at the same time, only one of them finds no
    // error yet and stores its own, so the three values always belong together
    if (atomicCAS(error_code.gpu(), int(ErrorCode::none), int(code)) != int(ErrorCode::none)) return;
    error_particle.gpu()[0] = id.gpu()[i];
    error_step.gpu()[0]     = step;
}

void check_state(
          Fields&   f,
    const CellGrid& grid,
          uint64_t  step) {

    const int n = int(f.N);
    check_state_kernel<<<blocks(n), threads>>>(
        f.velocity, f.energy, f.density, f.stress, f.position, f.id,
        grid, step, f.step_active,
        f.error_code, f.error_particle, f.error_step);
    SPH_CUDA(cudaGetLastError());
}

void throw_on_error(Fields& f) {
    f.error_code.sync_cpu();
    const ErrorCode code = ErrorCode(f.error_code.cpu()[0]);
    if (code == ErrorCode::none) return;

    f.error_particle.sync_cpu();
    f.error_step.sync_cpu();
    throw std::runtime_error(
        "step " + std::to_string(f.error_step.cpu()[0]) +
        ", particle " + std::to_string(f.error_particle.cpu()[0]) +
        ": " + describe(code));
}

} // namespace sph
