#pragma once

#include "core/fields.hpp"
#include "materials/material.hpp"
#include <memory>
#include <string>
#include <vector>

namespace sph {

// Parameters of one model, one row per material ID. Materials that do not
// use the model have an inactive row, so one launch covers all materials.
template<class Model>
struct ModelRow {
    Model model{};
    Real density{}; // reference density of the material
    bool active{};
};

// One independent kernel launch: reads fields, writes fields, and knows no
// other step. The virtual call happens once per step on the host only.
class MaterialStep {
public:
    virtual ~MaterialStep() = default;
    virtual Phase phase() const = 0;
    virtual const char* name() const = 0;
    virtual void run(Fields& f, Real dt) const = 0;
};

using MaterialSteps = std::vector<std::unique_ptr<MaterialStep>>;

// The models used by the given materials, ordered by phase. Assembled once at
// runtime; models no material uses are neither allocated nor launched.
class MaterialPipeline {
    MaterialSteps steps_;
public:
    MaterialPipeline(Fields& f, const std::vector<Material>& materials);
    void run(Fields& f, Real dt) const;
    void run(Fields& f, Real dt, Phase phase) const;
    std::string description() const;
};

} // namespace sph
