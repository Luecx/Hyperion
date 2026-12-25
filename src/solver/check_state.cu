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
// in:  velocity  velocity of each particle
//      energy    internal energy per mass
//      density   density
//      stress    total stress, contains the results of all material models
//      position  position
//      id        number of the particle for the error message
//      grid      only used to check that the position has a valid cell
//      step      number of the step for the error message, 0 for the initial state
// out: status    error_code, error_particle and error_step of the first error
//
// If there is an error already, all three stay as they are.
__global__ void check_state_kernel(
    const Field<Vec3>         velocity,
    const Field<Real>         energy,
    const Field<Real>         density,
    const Field<Sym3>         stress,
    const Field<Vec3>         position,
    const Field<Index>        id,
    const CellGrid            grid,
    const uint64_t            step,
          Field<SolverStatus> status) {

    const int i = thread_index();
    if (i >= int(position.size())) return;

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
    SolverStatus* out = status.gpu();
    if (atomicCAS(&out->error_code, int(ErrorCode::none), int(code)) != int(ErrorCode::none)) return;
    out->error_particle = id.gpu()[i];
    out->error_step     = step;
}

void check_state(
          Fields&   f,
    const CellGrid& grid,
          uint64_t  step) {

    const int n = int(f.N);
    constexpr int threads = 256;
    check_state_kernel<<<blocks(n, threads), threads>>>(
        f.velocity, f.energy, f.density, f.stress, f.position, f.id,
        grid, step, f.status);
    SPH_CUDA(cudaGetLastError());
}

void throw_on_error(Fields& f) {
    f.status.sync_cpu();
    const SolverStatus& status = f.status.cpu()[0];

    const ErrorCode code = ErrorCode(status.error_code);
    if (code == ErrorCode::none) return;

    throw std::runtime_error(
        "step " + std::to_string(status.error_step) +
        ", particle " + std::to_string(status.error_particle) +
        ": " + describe(code));
}

} // namespace sph
