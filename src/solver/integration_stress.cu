#include "materials/deviator.h"
#include "solver/integration.h"

namespace sph {

// Combines the results of the material models to the total stress.
//
//   stress = deviator - pressure * identity
//
// Has to run after all material models. The next step uses this stress for the
// momentum and the energy.
//
// in:  pressure     pressure, positive in compression
//      deviator     deviatoric stress, zero for materials without strength
//      step_active  0 if the neighbor list is outdated, then nothing is done
// out: stress       total stress of each particle
//
// NaN from any material model stays NaN in the stress.
__global__ void assemble_stress_kernel(
    const Field<Real> pressure,
    const Field<Sym3> deviator,
    const Field<int>  step_active,
          Field<Sym3> stress) {

    const int i = thread_index();
    if (i >= int(stress.size()) || !*step_active.gpu()) return;

    stress.gpu()[i] = total_stress(pressure.gpu()[i], deviator.gpu()[i]);
}

void assemble_stress(Fields& f) {
    const int n = int(f.N);
    assemble_stress_kernel<<<blocks(n), threads>>>(
        f.pressure, f.deviator, f.step_active, f.stress);
    SPH_CUDA(cudaGetLastError());
}

} // namespace sph
