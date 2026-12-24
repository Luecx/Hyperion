#pragma once

#include "core/failure.hpp"
#include <iomanip>
#include <sstream>
#include <string>

namespace sph {

inline const char* stage_name(FailureStage stage) {
    switch (stage) {
    case FailureStage::correction: return "correction";
    case FailureStage::weighted_stress: return "weighted_stress";
    case FailureStage::momentum: return "momentum";
    case FailureStage::kinematics: return "kinematics";
    case FailureStage::energy: return "energy";
    case FailureStage::density: return "density";
    case FailureStage::eos: return "eos";
    case FailureStage::strength: return "strength";
    case FailureStage::damage: return "damage";
    case FailureStage::stress: return "stress";
    case FailureStage::drift: return "drift";
    default: return "unknown";
    }
}

inline const char* reason_name(FailureReason reason) {
    switch (reason) {
    case FailureReason::density: return "nonfinite or nonpositive density";
    case FailureReason::energy: return "nonfinite specific internal energy";
    case FailureReason::stress: return "nonfinite stress";
    case FailureReason::position: return "nonfinite position";
    case FailureReason::velocity: return "nonfinite velocity";
    case FailureReason::coordinate: return "Morton coordinate range exceeded";
    case FailureReason::eos_reference_density: return "invalid EOS reference density";
    case FailureReason::eos_compression_pole: return "EOS compression limit exceeded";
    case FailureReason::eos_pressure: return "nonfinite EOS pressure or sound speed";
    case FailureReason::jc_input: return "invalid Johnson-Cook input or history";
    case FailureReason::jc_trial_stress: return "nonfinite Johnson-Cook trial equivalent stress";
    case FailureReason::jc_initial_yield: return "invalid initial yield stress";
    case FailureReason::jc_return_bracket: return "invalid radial-return bracket";
    case FailureReason::jc_flow_stress: return "nonfinite radial-return flow stress";
    case FailureReason::damage_singularity: return "singular fracture triaxiality";
    case FailureReason::damage_fracture_strain: return "nonfinite fracture strain";
    case FailureReason::correction_matrix: return "invalid regularized moment matrix";
    case FailureReason::jc_result: return "nonfinite Johnson-Cook result or history";
    case FailureReason::damage_input: return "invalid damage history";
    case FailureReason::damage_result: return "nonfinite damage";
    default: return "unknown";
    }
}

inline std::string format_failure(const FailureRecord& r, Real dt) {
    std::ostringstream out;
    out << std::setprecision(std::numeric_limits<Real>::max_digits10);
    auto vec = [&](const char* name, Vec3 v) {
        out << "\n  " << name << " = [" << v.x << ", " << v.y << ", " << v.z << ']';
    };
    auto stress = [&](const char* name, Sym3 s) {
        out << "\n  " << name << " (xx yy zz xy xz yz) = ["
            << s.xx << ", " << s.yy << ", " << s.zz << ", "
            << s.xy << ", " << s.xz << ", " << s.yz << ']';
    };
    out << "First GPU failure:"
        << "\n  step = " << r.step << " | attempted time = " << double(r.step)*double(dt)
        << " | dt = " << dt
        << "\n  kernel = " << stage_name(FailureStage(r.stage))
        << "\n  reason = " << reason_name(r.reason)
        << "\n  particle_id = " << r.particle_id << " | material_id = " << r.material_id
        << " | sorted_index = " << r.sorted_index;
    vec("position",r.position);
    vec("velocity",r.velocity);
    out << "\n  density = " << r.density << "\n  specific_energy = " << r.energy
        << "\n  pressure = " << r.pressure;
    stress("stress",r.stress);
    out << "\n  plastic_strain = " << r.history.plastic_strain
        << " | damage = " << r.history.damage << " | spalled = " << r.history.spalled;
    if (r.has_gradient) {
        out << "\n  velocity_grad =";
        for (int i=0;i<3;++i)
            out << "\n    [" << r.velocity_grad.a[i][0] << ", "
                << r.velocity_grad.a[i][1] << ", " << r.velocity_grad.a[i][2] << ']';
        out << "\n  dt*trace(velocity_grad) = " << dt*trace(r.velocity_grad);
    }
    if (r.has_trial_value) out << "\n  trial_" << stage_name(FailureStage(r.stage)) << " = " << r.trial_value;
    if (r.has_trial_stress) stress("trial_stress",r.trial_stress);
    if (r.has_trial_vector)
        vec(FailureStage(r.stage)==FailureStage::momentum ? "trial_velocity" : "trial_position",r.trial_vector);
    return out.str();
}

} // namespace sph
