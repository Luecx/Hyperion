#include "core/smoothing_kernel.hpp"
#include "kernels/kernels.hpp"
#include "materials/models.hpp"
#include <algorithm>
#include <numeric>
#include <random>
#include <iostream>

using namespace sph;

void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

template<class T>
std::vector<T> read(const Field<T>& field) {
    std::vector<T> values(field.size());
    if (!values.empty())
        SPH_CUDA(cudaMemcpy(values.data(), field.data(), values.size() * sizeof(T), cudaMemcpyDeviceToHost));
    return values;
}

void upload_positions(Fields& f, const std::vector<Vec3>& p) {
    std::vector<Index> ids(f.N);
    std::iota(ids.begin(), ids.end(), Index(0));
    SPH_CUDA(cudaMemcpy(f.position.data(), p.data(), f.N * sizeof(Vec3), cudaMemcpyHostToDevice));
    SPH_CUDA(cudaMemcpy(f.id.data(), ids.data(), f.N * sizeof(Index), cudaMemcpyHostToDevice));
    SPH_CUDA(cudaMemset(f.velocity.data(), 0, f.N * sizeof(Vec3)));
    SPH_CUDA(cudaMemset(f.mass.data(), 0, f.N * sizeof(Real)));
    SPH_CUDA(cudaMemset(f.density.data(), 0, f.N * sizeof(Real)));
    SPH_CUDA(cudaMemset(f.energy.data(), 0, f.N * sizeof(Real)));
    SPH_CUDA(cudaMemset(f.stress.data(), 0, f.N * sizeof(Sym3)));
    SPH_CUDA(cudaMemset(f.pressure.data(), 0, f.N * sizeof(Real)));
    SPH_CUDA(cudaMemset(f.sound_speed.data(), 0, f.N * sizeof(Real)));
    SPH_CUDA(cudaMemset(f.deviator.data(), 0, f.N * sizeof(Sym3)));
    SPH_CUDA(cudaMemset(f.failed.data(), 0, f.N * sizeof(Byte)));
    // Registered model state must follow its particle through the sort.
    f.add_state("test_state");
    std::vector<Real> tags(ids.begin(), ids.end());
    SPH_CUDA(cudaMemcpy(f.state("test_state"), tags.data(), f.N * sizeof(Real), cudaMemcpyHostToDevice));
    SPH_CUDA(cudaMemset(f.material.data(), 0, f.N * sizeof(Index)));
    SPH_CUDA(cudaMemset(f.error.data(), 0, sizeof(int)));
    SPH_CUDA(cudaMemset(f.first_failure.data(), 0, sizeof(FailureRecord)));
}

int main() try {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices) {
        std::cout << "SKIP: no CUDA device\n";
        return 77;
    }

    std::vector<Vec3> p = {{0,0,0}, {-1,0,0}, {1,0,0}, {-0.001f,0,0}, {0.999f,0,0}, {0,0,0},
        {Real(cell_bias-1),0,0}, {Real(-cell_bias),0,0}};
    std::mt19937 rng(123);
    std::uniform_real_distribution<Real> random(-3,3);
    for (int i=0; i<250; ++i)
        p.push_back({random(rng) + Real(1000*(i%2)), random(rng), random(rng)});

    Fields f(p.size());
    f.temporary.resize_discard(std::max({sorting_workspace(f), grid_workspace(f), neighbors_workspace(f)}));
    constexpr Real radius = 1;

    for (int pass=0; pass<3; ++pass) {
        if (pass) for (size_t i=8; i<p.size(); ++i)
            p[i].x += Real(0.43)*(int(i%3)-1);

        upload_positions(f, p);
        compute_keys(f, radius, {});
        sort_particles(f);
        build_grid(f, radius, {});
        count_neighbors(f, radius);
        scan_neighbor_counts(f, true);
        build_neighbors(f, radius);
        store_reference_positions(f);
        SPH_CUDA(cudaDeviceSynchronize());

        require(read(f.error)[0] == 0, "unexpected grid error");
        const int c = read(f.cell_count)[0];
        auto keys = read(f.cell_keys);
        auto offsets = read(f.cell_offsets);
        auto pos = read(f.position);
        auto id = read(f.id);
        auto ordered = id;
        auto tags = read(f.states.at("test_state").values);
        std::sort(ordered.begin(), ordered.end());

        require(offsets[0] == 0 && size_t(offsets[c]) == f.N, "grid coverage");
        for (size_t i=0; i<f.N; ++i) {
            require(ordered[i] == i, "id permutation is not bijective");
            require(dot(pos[i]-p[id[i]], pos[i]-p[id[i]]) == 0, "reordered particle mapping");
            require(tags[i] == Real(id[i]), "registered state not reordered");
        }
        for (int i=0; i<c; ++i) {
            require(offsets[i] < offsets[i+1] && (i==0 || keys[i-1]<keys[i]), "cell ordering");
            for (int j=offsets[i]; j<offsets[i+1]; ++j) {
                CellCoord coord{};
                require(cell_coordinate(pos[j], {}, radius, coord) && morton(coord)==keys[i], "cell key mismatch");
            }
        }

        auto row = read(f.neighbor_offsets);
        auto neighbors = read(f.neighbors);
        require(row[0] == 0 && row.back() == neighbors.size(), "CSR coverage");
        require(f.kernel_gradients.size() == neighbors.size(), "gradient cache size");
        for (size_t i=0; i<f.N; ++i) {
            require(row[i] <= row[i+1] && row[i+1] <= neighbors.size(), "CSR offsets");
            std::vector<int> expected;
            for (size_t j=0; j<f.N; ++j) {
                Vec3 d = pos[i]-pos[j];
                if (i!=j && dot(d,d)<radius*radius) expected.push_back(int(j));
            }
            std::vector<int> actual(neighbors.begin()+row[i], neighbors.begin()+row[i+1]);
            std::sort(actual.begin(), actual.end());
            require(actual == expected, "missing or duplicate CSR neighbor");
        }
    }

    // Invalid coordinate is detected and excluded from cell and CSR ranges.
    p[0].x = Real(cell_bias);
    upload_positions(f, p);
    compute_keys(f, radius, {});
    sort_particles(f);
    build_grid(f, radius, {});
    count_neighbors(f, radius);
    scan_neighbor_counts(f, false);
    build_neighbors(f, radius);
    SPH_CUDA(cudaDeviceSynchronize());
    require(read(f.error)[0]&invalid_coordinate, "invalid position not flagged");
    require(read(f.cell_offsets)[read(f.cell_count)[0]]==int(f.N)-1, "invalid point included");
    auto row = read(f.neighbor_offsets);
    require(row[f.N]==row[f.N-1], "invalid particle has neighbors");
    // Buffer growth and shrink: preserve values for ordinary resize, and
    // retain allocation for discard-resize within existing capacity.
    Field<int> buffer(1);
    int value=17;
    SPH_CUDA(cudaMemcpy(buffer.data(), &value, sizeof(int), cudaMemcpyHostToDevice));
    buffer.resize(20);
    require(read(buffer)[0]==17, "resize did not preserve data");
    int* address=buffer.data();
    buffer.resize_discard(2);
    require(buffer.data()==address && buffer.capacity()>=20 && buffer.size()==2, "scratch capacity not reused");
    buffer.resize_discard(15);
    require(buffer.data()==address && buffer.size()==15, "scratch regrowth within capacity");
    // Force a material failure in one isolated particle: verify the snapshot
    // and that another failing launch cannot replace the first record.
    Fields bad(1);
    upload_positions(bad,{{0,0,0}});
    Real rho = 1;
    Mat3 L{};
    L.a[0][0] = 2000;
    int active = 1;
    SPH_CUDA(cudaMemcpy(bad.density.data(),&rho,sizeof(rho),cudaMemcpyHostToDevice));
    SPH_CUDA(cudaMemcpy(bad.velocity_grad.data(),&L,sizeof(L),cudaMemcpyHostToDevice));
    SPH_CUDA(cudaMemcpy(bad.step_active.data(),&active,sizeof(active),cudaMemcpyHostToDevice));
    bad.attempted_step=123;
    update_density(bad,1);
    auto failure=read(bad.first_failure)[0];
    require(failure.stage==int(FailureStage::density) &&
        failure.reason==FailureReason::density && failure.step==123 &&
        failure.particle_id==0 && failure.has_gradient &&
        failure.has_trial_value && failure.trial_value==0,
        "incorrect first-failure snapshot");
    bad.attempted_step=124;
    update_density(bad,1);
    require(read(bad.first_failure)[0].step==123,"first failure overwritten");
    // A trace row survives an invalid material update and uses the stable ID.
    SPH_CUDA(cudaMemcpy(bad.mass.data(),&rho,sizeof(rho),cudaMemcpyHostToDevice));
    bad.density_sum.resize_discard(1);
    bad.trace_index.resize_discard(1);
    bad.trace_records.resize_discard(1);
    SPH_CUDA(cudaMemset(bad.neighbor_offsets.data(),0,2*sizeof(Offset)));
    SPH_CUDA(cudaMemset(bad.rebuild_needed.data(),0,sizeof(int)));
    SPH_CUDA(cudaMemset(bad.accepted_steps.data(),0,sizeof(int)));
    SPH_CUDA(cudaMemset(bad.error.data(),0,sizeof(int)));
    SPH_CUDA(cudaMemset(bad.first_failure.data(),0,sizeof(FailureRecord)));
    compute_correction(bad,1,true,false,true);
    auto B=read(bad.correction)[0];
    require(B.xx==0 && B.yy==0 && B.zz==0 && read(bad.correction_errors)[0]==0,
        "empty support produced a correction failure or nonzero operator");
    find_trace_index(bad,0);
    compute_density_sum(bad,1);
    trace_before(bad,1,true);
    update_density(bad,1);
    trace_after(bad);
    auto tr=read(bad.trace_records)[0];
    require(tr.step==124 && tr.particle==0 && tr.density_before==1 &&
        tr.density_after==1 && tr.density_sum==smoothing_kernel(0,1) && tr.density_self==smoothing_kernel(0,1) && !tr.correction_failed && tr.active_neighbors==0 &&
        tr.error_flags==invalid_state && trace(tr.gradient)==2000,
        "incorrect trace record on material failure");
    // Density diagnostic against a brute-force mass sum. Deliberately include
    // extra buffered entries outside 2h, coincident particles, unequal masses,
    // and an isolated particle. The self term must be included exactly once.
    std::vector<Vec3> dp={{0,0,0},{1,0,0},{Real(2.1),0,0},{0,0,0},{20,0,0}};
    std::vector<Real> dm={2,3,5,7,11};
    Fields ds(dp.size());
    upload_positions(ds,dp);
    SPH_CUDA(cudaMemcpy(ds.mass.data(),dm.data(),dm.size()*sizeof(Real),cudaMemcpyHostToDevice));
    SPH_CUDA(cudaMemcpy(ds.step_active.data(),&active,sizeof(active),cudaMemcpyHostToDevice));
    ds.density_sum.resize_discard(ds.N);
    std::vector<Offset> dr(ds.N+1);
    std::vector<int> dn;
    for (size_t i=0;i<ds.N;++i) {
        for(size_t j=0;j<ds.N;++j)
            if(i!=j && dot(dp[i]-dp[j],dp[i]-dp[j])<Real(9)) dn.push_back(int(j));
        dr[i+1]=dn.size();
    }
    ds.resize_neighbors(dn.size(),false);
    SPH_CUDA(cudaMemcpy(ds.neighbor_offsets.data(),dr.data(),dr.size()*sizeof(Offset),cudaMemcpyHostToDevice));
    SPH_CUDA(cudaMemcpy(ds.neighbors.data(),dn.data(),dn.size()*sizeof(int),cudaMemcpyHostToDevice));
    compute_density_sum(ds,1);
    auto actual_density=read(ds.density_sum);
    for(size_t i=0;i<ds.N;++i) {
        Real expected=0;
        for(size_t j=0;j<ds.N;++j)
            expected+=dm[j]*smoothing_kernel(std::sqrt(dot(dp[i]-dp[j],dp[i]-dp[j])),Real(1));
        require(std::abs(actual_density[i]-expected)<Real(1e-5),"density sum differs from brute force");
    }
    require(actual_density.back()==dm.back()*smoothing_kernel(0,1),"isolated particle self density");
    std::cout << "PASS: sparse grid, CSR vs brute force, permutation, moving and invalid coordinates\n";
    return 0;
} catch(const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
