#include "kernels/kernels.hpp"
#include "core/gradient_correction.hpp"
#include "core/smoothing_kernel.hpp"

namespace sph {

__global__ void find_trace_index_kernel(int n, const Index* ids, Index target, int* index) {
    const int i = int(blockIdx.x)*blockDim.x+threadIdx.x;
    if (i<n && ids[i]==target) *index=i;
}

void find_trace_index(Fields& f, Index target) {
    SPH_CUDA(cudaMemsetAsync(f.trace_index.data(),0xff,sizeof(int),0));
    find_trace_index_kernel<<<blocks(int(f.N)),threads>>>(int(f.N),f.id.data(),target,f.trace_index.data());
    SPH_CUDA(cudaGetLastError());
}

// At this point positions and densities are unchanged since compute_correction,
// and velocities are the ones used by compute_kinematics.
__global__ void trace_before_kernel(
    const int* index, const int* active, const int* accepted, TraceRecord* records,
    uint64_t step, const Index* ids, const Index* material,
    const Vec3* x, const Vec3* v, const Real* mass, const Real* rho, const Real* rho_sum, const Real* energy,
    const Sym3* stress, const Real* plastic_strain, const Real* damage, const Byte* failed, const Sym3* correction,
    const Mat3* L, const Offset* offsets, const int* neighbors, Real h, bool renormalize) {
    if (!*active || *index<0) return;
    const int i=*index;
    TraceRecord r{};
    r.step=step; r.particle=ids[i]; r.material=material[i]; r.sorted_index=i;
    r.x=x[i]; r.v=v[i]; r.density_before=rho[i]; r.energy_before=energy[i];
    r.density_sum=rho_sum[i]; r.density_self=mass[i]*smoothing_kernel(Real(0),h);
    r.stress_before=stress[i]; r.history_before=read_history(plastic_strain,damage,failed,i);
    r.correction=correction[i]; r.gradient=L[i];
    r.correction_enabled=renormalize;
    r.buffered_neighbors=offsets[i+1]-offsets[i];
    for (Offset e=offsets[i];e<offsets[i+1];++e) {
        const int j=neighbors[e];
        const Vec3 d=x[i]-x[j];
        const Vec3 g=smoothing_kernel_gradient(d,h);
        if (g.x==0 && g.y==0 && g.z==0) continue;
        ++r.active_neighbors;
        if (!finite(rho[i]) || rho[i]<=0) continue;
        const Real w=mass[j]/rho[i];
        add_to_moment(r.moment,d,g,w);
        outer_add(r.raw_gradient,v[j]-v[i],g,w);
    }
    Sym3 unused{};
    r.correction_failed=renormalize && finite(rho[i]) && rho[i]>0 && !gradient_correction(r.moment,unused);
    records[*accepted-1]=r;
}

void trace_before(Fields& f, Real h, bool renormalize) {
    if (f.density_sum.size()!=f.N) throw std::invalid_argument("trace requires density_sum");
    trace_before_kernel<<<1,1>>>(f.trace_index.data(),f.step_active.data(),f.accepted_steps.data(),
        f.trace_records.data(),f.attempted_step,f.id.data(),f.material.data(),f.position.data(),
        f.velocity.data(),f.mass.data(),f.density.data(),f.density_sum.data(),f.energy.data(),f.stress.data(),
        f.state(plastic_strain_state),f.state(damage_state),f.failed.data(),f.correction.data(),f.velocity_grad.data(),
        f.neighbor_offsets.data(),f.neighbors.data(),h,renormalize);
    SPH_CUDA(cudaGetLastError());
}

__global__ void trace_after_kernel(
    const int* index, const int* active, const int* accepted, const int* error, TraceRecord* records,
    const Real* rho, const Real* energy, const Sym3* stress, const Real* plastic_strain, const Real* damage, const Byte* failed) {
    if (!*active || *index<0) return;
    const int i=*index;
    auto& r=records[*accepted-1];
    r.density_after=rho[i]; r.energy_after=energy[i];
    r.stress_after=stress[i]; r.history_after=read_history(plastic_strain,damage,failed,i); r.error_flags=*error;
}

void trace_after(Fields& f) {
    trace_after_kernel<<<1,1>>>(f.trace_index.data(),f.step_active.data(),f.accepted_steps.data(),
        f.error.data(),f.trace_records.data(),f.density.data(),f.energy.data(),
        f.stress.data(),f.state(plastic_strain_state),f.state(damage_state),f.failed.data());
    SPH_CUDA(cudaGetLastError());
}

} // namespace sph
