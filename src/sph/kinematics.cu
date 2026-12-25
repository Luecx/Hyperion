#include "math/kernel.h"
#include "sph/interactions.h"

namespace sph {

__global__ void compute_kinematics_kernel(
    int n, const Field<Vec3> position, const Field<Vec3> velocity, const Field<Real> mass,
    const Field<Real> density, const Field<Sym3> correction, const NeighborList list,
    Real h, Field<Mat3> velocity_grad,
    const Field<int> step_active) {
    const int i = int(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n || !*step_active.gpu()) return;

    const Real rho = density.gpu()[i];
    const Vec3 xi  = position.gpu()[i];
    const Vec3 vi  = velocity.gpu()[i];
    Mat3 L{};

    for (Offset e = list.offsets.gpu()[i]; e < list.offsets.gpu()[i + 1]; ++e) {
        const int  j = list.neighbors.gpu()[e];
        const Vec3 g = kernel_grad(xi - position.gpu()[j], h);
        if (g.x() == 0 && g.y() == 0 && g.z() == 0) continue;
        L += outer((velocity.gpu()[j] - vi) * (mass.gpu()[j] / rho), g);
    }

    velocity_grad.gpu()[i] = L * correction.gpu()[i];
}

void compute_kinematics(Fields& f, const NeighborList& neighbors, Real h) {
    const int n = int(f.N);
    compute_kinematics_kernel<<<blocks(n), threads>>>(
        n, f.position, f.velocity, f.mass, f.density, f.correction, neighbors, h,
        f.velocity_grad, f.step_active);
    SPH_CUDA(cudaGetLastError());
}

} // namespace sph
