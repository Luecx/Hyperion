#pragma once

#include "core/failure_reason.hpp"
#include "materials/johnson_cook.hpp"

namespace sph {

enum class FailureStage : int {
    none, correction, weighted_stress, momentum, kinematics,
    elastic, johnson_cook, drift
};

// One record for the entire solver. Only the first failing thread writes it.
struct FailureRecord {
    int stage;
    FailureReason reason;
    uint64_t step;
    Index particle_id, material_id;
    int sorted_index;
    Vec3 position, velocity;
    Real density, energy;
    Sym3 stress;
    JohnsonCookState history;
    bool has_gradient;
    Mat3 velocity_grad;
    bool has_material_trial, has_pressure, has_trial_stress, has_trial_vector;
    Real trial_density, trial_energy, trial_pressure;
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
    const Real *density, *energy;
    const Sym3* stress;
    const JohnsonCookState* history;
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
    r.stress = v.stress[i];
    r.history = v.history[i];
    // Before material integration the gradient may belong to a previous step.
    r.has_gradient = stage == FailureStage::elastic ||
        stage == FailureStage::johnson_cook || stage == FailureStage::drift;
    if (r.has_gradient) r.velocity_grad = v.velocity_grad[i];
    return &r;
}

__device__ inline void capture_material_failure(
    FailureView v, int i, FailureStage stage, FailureReason reason, int flag,
    Real rho, Real energy, bool has_pressure = false, Real pressure = 0,
    bool has_stress = false, Sym3 stress = {}) {
    auto* r = capture_failure(v,i,stage,reason,flag);
    if (!r) return;
    r->has_material_trial = true;
    r->trial_density = rho;
    r->trial_energy = energy;
    r->has_pressure = has_pressure;
    r->trial_pressure = pressure;
    r->has_trial_stress = has_stress;
    r->trial_stress = stress;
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
