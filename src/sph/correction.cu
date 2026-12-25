#include "math/kernel.h"
#include "sph/correction.h"
#include "sph/interactions.h"

namespace sph {

__global__ void compute_correction_kernel(
    int n, const Field<Vec3> position, const Field<Real> mass, const Field<Real> density,
    const NeighborList list, Field<Sym3> correction, Real h, bool enabled,
    const Field<int> rebuild_needed, Field<int> step_active, Field<int> accepted_steps) {
    const int i = int(blockIdx.x) * blockDim.x + threadIdx.x;

    // One thread decides for all later kernels of this step. The threads of this
    // kernel must not read step_active, they check rebuild_needed themselves.
    const bool active = !*rebuild_needed.gpu();
    if (i == 0) {
        *step_active.gpu() = active;
        if (active) ++*accepted_steps.gpu();
    }
    if (i >= n || !active) return;

    const Vec3 xi  = position.gpu()[i];
    const Real rho = density.gpu()[i];

    Sym3 B = Sym3::identity();

    if (enabled) {
        Sym3 M{};
        for (Offset e = list.offsets.gpu()[i]; e < list.offsets.gpu()[i + 1]; ++e) {
            const int  j = list.neighbors.gpu()[e];
            const Vec3 d = xi - position.gpu()[j];
            const Vec3 g = kernel_grad(d, h);
            if (g.x() != 0 || g.y() != 0 || g.z() != 0)
                add_moment(M, d, g, mass.gpu()[j] / rho);
        }

        B = regularized_moment(M);
    }

    correction.gpu()[i] = B;
}

__global__ void compute_weighted_stress_kernel(
    int n, const Field<Sym3> stress, const Field<Sym3> correction, const Field<Real> density,
    Field<Mat3> weighted, const Field<int> step_active) {
    const int i = int(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n || !*step_active.gpu()) return;

    weighted.gpu()[i] = weighted_stress(stress.gpu()[i], correction.gpu()[i], density.gpu()[i]);
}

void compute_correction(Fields& f, const NeighborList& neighbors, Real h, bool enabled) {
    const int n = int(f.N);

    compute_correction_kernel<<<blocks(n), threads>>>(
        n, f.position, f.mass, f.density, neighbors, f.correction, h, enabled,
        f.rebuild_needed, f.step_active, f.accepted_steps);
    SPH_CUDA(cudaGetLastError());
}

void compute_weighted_stress(Fields& f) {
    const int n = int(f.N);
    compute_weighted_stress_kernel<<<blocks(n), threads>>>(
        n, f.stress, f.correction, f.density, f.weighted_stress, f.step_active);
    SPH_CUDA(cudaGetLastError());
}

} // namespace sph
