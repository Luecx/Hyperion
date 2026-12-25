#include "materials/update.h"

namespace sph {

// Runs all models of the material of each particle.
//
// in:     start              true: set the start values, false: one time step
//         materials          list of all materials
//         material           material of each particle
//         velocity_grad      velocity gradient L of this step
//         density            density, already updated in this step
//         dt                 time step
// in/out: energy             internal energy per mass, only written at the start
//         pressure           pressure, positive in compression
//         sound_speed        speed of sound
//         deviator           stress without pressure
//         plastic_increment  plastic strain of this step
//         failed             FailedFlag bits
//         state              values that the models keep, see State
__global__ void update_materials_kernel(
    const bool            start,
    const Field<Material> materials,
    const Field<Index>    material,
    const Field<Mat3>     velocity_grad,
    const Field<Real>     density,
    const Real            dt,
          Field<Real>     energy,
          Field<Real>     pressure,
          Field<Real>     sound_speed,
          Field<Sym3>     deviator,
          Field<Real>     plastic_increment,
          Field<Byte>     failed,
          Field<Real>     state) {

    const int i = thread_index();
    const int n = int(material.size());
    if (i >= n) return;

    const Material& m = materials.gpu()[material.gpu()[i]];

    const MaterialPoint p = {
        velocity_grad.gpu()[i],
        density.gpu()[i],
        m.density(),
        dt,
        energy.gpu()[i],
        pressure.gpu()[i],
        sound_speed.gpu()[i],
        deviator.gpu()[i],
        plastic_increment.gpu()[i],
        failed.gpu()[i]};
    const State own = {state.gpu() + i, n};

    if (start) m.init(p, own);
    else       m.update(p, own);
}

static void run(
    const bool             start,
          Fields&          f,
    const Field<Material>& materials,
    const Real             dt) {

    constexpr int threads = 256;
    update_materials_kernel<<<blocks(int(f.N), threads), threads>>>(
        start, materials, f.material, f.velocity_grad, f.density, dt,
        f.energy, f.pressure, f.sound_speed, f.deviator, f.plastic_increment, f.failed, f.material_state);
    SPH_CUDA(cudaGetLastError());
}

void init_materials(Fields& f, const Field<Material>& materials) {
    run(true, f, materials, 0);
}

void update_materials(Fields& f, const Field<Material>& materials, Real dt) {
    run(false, f, materials, dt);
}

} // namespace sph
