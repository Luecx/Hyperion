#include "kernels/kernels.hpp"
#include "core/density.hpp"

namespace sph {

// Diagnostic only: this field is not consumed by the physics kernels.
// Uses the buffered CSR, but evaluates W at current positions with support 2h.
__global__ void compute_density_sum_kernel(
    int n, const Vec3* position, const Real* mass,
    const Offset* offsets, const int* neighbors, Real h,
    const int* step_active, Real* density_sum) {
    const int i=int(blockIdx.x)*blockDim.x+threadIdx.x;
    if (i>=n || !*step_active) return;
    const Vec3 xi=position[i];
    Real rho=mass[i]*smoothing_kernel(Real(0),h);
    for (Offset e=offsets[i];e<offsets[i+1];++e) {
        const int j=neighbors[e];
        // CSR excludes the particle itself.
        rho += density_contribution(xi-position[j],mass[j],h);
    }
    density_sum[i]=rho;
}

void compute_density_sum(Fields& f, Real h) {
    if (f.density_sum.size()!=f.N)
        throw std::invalid_argument("density_sum field must be allocated before computing");
    compute_density_sum_kernel<<<blocks(int(f.N)),threads>>>(int(f.N),f.position.data(),f.mass.data(),
        f.neighbor_offsets.data(),f.neighbors.data(),h,f.step_active.data(),f.density_sum.data());
    SPH_CUDA(cudaGetLastError());
}

} // namespace sph
