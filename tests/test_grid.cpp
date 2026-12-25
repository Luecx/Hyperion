#include "grid/cell_grid.h"
#include "grid/morton.h"
#include "grid/neighbor_list.h"
#include "grid/particle_order.h"
#include "solver/integration.h"
#include "sph/interactions.h"
#include <algorithm>
#include <iostream>
#include <random>
#include <vector>

using namespace sph;

void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

template<class T>
void clear(Field<T>& field) {
    SPH_CUDA(cudaMemset(field.gpu(), 0, field.size() * sizeof(T)));
}

template<class T>
void set(Field<T>& field, const T& value) {
    field.malloc_cpu();
    std::fill(field.cpu(), field.cpu() + field.size(), value);
    field.sync_gpu();
}

// Copies a field to the CPU and returns the pointer
template<class T>
const T* read(Field<T>& field) {
    field.sync_cpu();
    return field.cpu();
}

// Particle i gets the id i. Its material state is i, i + N, i + 2N, ...
// Everything else is zero.
void fill(Fields& f, const std::vector<Vec3>& position) {
    f.position.malloc_cpu();
    f.id.malloc_cpu();
    f.material_state.malloc_cpu();
    for (size_t i = 0; i < f.N; ++i) {
        f.position.cpu()[i] = position[i];
        f.id.cpu()[i]       = Index(i);
    }
    for (size_t k = 0; k < f.material_state.size(); ++k) f.material_state.cpu()[k] = Real(k);
    f.position.sync_gpu();
    f.id.sync_gpu();
    f.material_state.sync_gpu();

    clear(f.velocity);
    clear(f.mass);
    clear(f.density);
    clear(f.energy);
    clear(f.pressure);
    clear(f.sound_speed);
    clear(f.deviator);
    clear(f.stress);
    clear(f.failed);
    clear(f.material);
}

void test_field() {
    Field<int> field(3);
    require(!field.cpu() && !field.gpu() && field.size() == 3, "field allocates too early");

    set(field, 7);
    field.cpu()[1] = 0;
    field.sync_cpu();
    require(field.cpu()[1] == 7, "GPU to CPU copy");

    // A copy shares the memory and must not free it
    {
        const Field<int> copy(field);
        require(copy.gpu() == field.gpu(), "copy does not share the memory");
    }
    field.sync_cpu();
    require(field.cpu()[2] == 7, "copy has freed the memory");

    // Growing frees the memory, anything that fits keeps it
    field.resize_discard(80);
    require(!field.cpu() && !field.gpu() && field.size() == 80, "growing keeps the old memory");
    field.malloc_gpu();
    const int* address = field.gpu();
    field.resize_discard(2);
    field.resize_discard(80);
    require(field.gpu() == address && field.size() == 80, "memory is not reused");
}

void test_search(int state_size) {
    std::vector<Vec3> p = {{0, 0, 0}, {-1, 0, 0}, {1, 0, 0}, {Real(-0.001), 0, 0}, {Real(0.999), 0, 0}, {0, 0, 0},
                           {Real(cell_bias - 1), 0, 0}, {Real(-cell_bias), 0, 0}};
    std::mt19937 rng(123);
    std::uniform_real_distribution<Real> random(-3, 3);
    for (int i = 0; i < 250; ++i) {
        const Real x = random(rng), y = random(rng), z = random(rng);
        p.push_back({x + Real(1000 * (i % 2)), y, z});
    }

    constexpr Real radius = 1;
    Fields f(p.size(), state_size);
    CellGrid grid(f.N, {}, radius);
    ParticleOrder order(f.N);
    NeighborList list(f.N);

    auto search = [&] {
        fill(f, p);
        order.compute(f.position, grid);
        f.reorder(order);
        grid.build(order.sorted_keys, f.position);
        list.build(f.position, grid, radius);
        SPH_CUDA(cudaDeviceSynchronize());
    };

    for (int pass = 0; pass < 3; ++pass) {
        if (pass) for (size_t i = 8; i < p.size(); ++i) p[i].x() += Real(0.43) * (int(i % 3) - 1);
        search();

        const Vec3*  position = read(f.position);
        const Index* id       = read(f.id);
        const Real*  state    = read(f.material_state);
        std::vector<Index> ordered(id, id + f.N);
        std::sort(ordered.begin(), ordered.end());
        for (size_t i = 0; i < f.N; ++i) {
            require(ordered[i] == i, "id permutation is not bijective");
            const Vec3 d = position[i] - p[id[i]];
            require(dot(d, d) == 0, "reordered particle mapping");
            for (int k = 0; k < state_size; ++k)
                require(state[k * f.N + i] == Real(k * f.N + id[i]), "material state not reordered");
        }

        const int  cells   = grid.count();
        const Key* keys    = read(grid.keys);
        const int* offsets = read(grid.offsets);
        require(offsets[0] == 0 && size_t(offsets[cells]) == f.N, "grid coverage");
        for (int c = 0; c < cells; ++c) {
            require(offsets[c] < offsets[c + 1] && (c == 0 || keys[c - 1] < keys[c]), "cell ordering");
            for (int i = offsets[c]; i < offsets[c + 1]; ++i)
                require(morton(grid.cell_of(position[i])) == keys[c], "cell key mismatch");
        }

        const Offset* row       = read(list.offsets);
        const int*    neighbors = read(list.neighbors);
        require(row[0] == 0 && row[f.N] == list.count() && list.neighbors.size() == list.count(), "CSR coverage");
        for (size_t i = 0; i < f.N; ++i) {
            require(row[i] <= row[i + 1], "CSR offsets");
            std::vector<int> expected;
            for (size_t j = 0; j < f.N; ++j) {
                const Vec3 d = position[i] - position[j];
                if (i != j && dot(d, d) < radius * radius) expected.push_back(int(j));
            }
            std::vector<int> actual(neighbors + row[i], neighbors + row[i + 1]);
            std::sort(actual.begin(), actual.end());
            require(actual == expected, "missing or duplicate CSR neighbor");
        }
    }

    // A particle outside the grid has no cell and no neighbors. The solver never
    // gets this far, because check_state() has already found the error.
    p[0].x() = Real(cell_bias);
    search();
    require(read(grid.offsets)[grid.count()] == int(f.N) - 1, "invalid point included");
    require(read(grid.particle_cell)[f.N - 1] == -1, "invalid particle has a cell");
    const Offset* row = read(list.offsets);
    require(row[f.N] == row[f.N - 1], "invalid particle has neighbors");
}

// A particle without neighbors gets a zero correction, which is no error
void test_no_neighbors() {
    Fields f(1, 0);
    fill(f, {{0, 0, 0}});
    set(f.mass, Real(1));
    set(f.density, Real(1));

    NeighborList list(1);
    clear(list.offsets);
    compute_correction(f, list, 1, true);

    const Sym3 B = read(f.correction)[0];
    require(B.xx() == 0 && B.yy() == 0 && B.zz() == 0,
            "empty support produced a nonzero operator");
}

int main() try {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices) {
        std::cout << "SKIP: no CUDA device\n";
        return 77;
    }

    test_field();
    for (int state_size : {0, 1, 3}) test_search(state_size);
    test_no_neighbors();
    std::cout << "PASS: fields, sparse grid, neighbors vs brute force, permutation, invalid coordinates\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
