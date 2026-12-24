#pragma once

#include "core/failure_reason.hpp"
#include "core/history.hpp"

namespace sph {

enum class FailureStage : int {
    none, correction, weighted_stress, momentum, kinematics,
    // From here on the velocity gradient belongs to the current step.
    energy, density, eos, strength, damage, stress, drift
};

// One record for the entire solver. Only the first failing thread writes it.
struct FailureRecord {
    int stage;
    FailureReason reason;
    uint64_t step;
    Index particle_id, material_id;
    int sorted_index;
    Vec3 position, velocity;
    Real density, energy, pressure;
    Sym3 stress;
    History history;
    bool has_gradient;
    Mat3 velocity_grad;
    bool has_trial_value, has_trial_stress, has_trial_vector;
    Real trial_value; // the scalar computed by the failing kernel
    Sym3 trial_stress;
    Vec3 trial_vector;
};

// References existing fields, not another allocation or particle state.
struct FailureView {
    FailureRecord* record;
    int* error;
    uint64_t step;
    const Index *id, *material;
    const Vec3 *position, *velocity;
    const Real *density, *energy, *pressure;
    const Sym3* stress;
    const Real *plastic_strain, *damage; // null if no model registered them
    const unsigned char* failed;
    const Mat3* velocity_grad;
};

#ifdef __CUDACC__
__device__ inline FailureRecord* capture_failure(
    FailureView v, int i, FailureStage stage, FailureReason reason, int flag) {
    atomicOr(v.error, flag);
    if (atomicCAS(&v.record->stage, 0, int(stage)) != 0) return nullptr;

    auto& r = *v.record;
    r.reason = reason;
    r.step = v.step;
    r.sorted_index = i;
    r.particle_id = v.id[i];
    r.material_id = v.material[i];
    r.position = v.position[i];
    r.velocity = v.velocity[i];
    r.density = v.density[i];
    r.energy = v.energy[i];
    r.pressure = v.pressure[i];
    r.stress = v.stress[i];
    r.history = read_history(v.plastic_strain,v.damage,v.failed,i);
    r.has_gradient = int(stage) > int(FailureStage::kinematics);
    if (r.has_gradient) r.velocity_grad = v.velocity_grad[i];
    return &r;
}

__device__ inline void capture_scalar_failure(
    FailureView v, int i, FailureStage stage, FailureReason reason, int flag, Real trial) {
    auto* r = capture_failure(v,i,stage,reason,flag);
    if (!r) return;
    r->has_trial_value = true;
    r->trial_value = trial;
}

__device__ inline void capture_stress_failure(
    FailureView v, int i, FailureStage stage, FailureReason reason, int flag, Sym3 trial) {
    auto* r = capture_failure(v,i,stage,reason,flag);
    if (!r) return;
    r->has_trial_stress = true;
    r->trial_stress = trial;
}

__device__ inline void capture_vector_failure(
    FailureView v, int i, FailureStage stage, FailureReason reason, int flag, Vec3 trial) {
    auto* r = capture_failure(v,i,stage,reason,flag);
    if (!r) return;
    r->has_trial_vector = true;
    r->trial_vector = trial;
}
#endif

} // namespace sph
