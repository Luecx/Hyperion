#include "materials/models.hpp"
#include <algorithm>

namespace sph {

namespace {

template<class Model>
class ModelStep final : public MaterialStep {
    Field<ModelRow<Model>> table_;
public:
    explicit ModelStep(const std::vector<ModelRow<Model>>& rows) : table_(rows.size()) {
        SPH_CUDA(cudaMemcpy(table_.data(), rows.data(), rows.size()*sizeof(rows[0]), cudaMemcpyHostToDevice));
    }
    Phase phase() const override { return Model::phase; }
    const char* name() const override { return Model::name; }
    void run(Fields& f, Real dt) const override { launch(f, table_.data(), dt); }
};

// Adds the step if any material uses the model. Returns the number of uses.
template<class Model>
int add(MaterialSteps& steps, Fields& f, const std::vector<Material>& materials) {
    std::vector<ModelRow<Model>> rows(materials.size());
    int uses = 0;
    for (size_t i = 0; i < materials.size(); ++i) {
        const Model* model = materials[i].find<Model>();
        if (!model) continue;
        rows[i] = {*model, materials[i].density(), true};
        register_state(f, *model);
        ++uses;
    }
    if (uses) steps.push_back(std::make_unique<ModelStep<Model>>(rows));
    return uses;
}

} // namespace

MaterialPipeline::MaterialPipeline(Fields& f, const std::vector<Material>& materials) {
    int used = 0;
    // Register new models here. The order of these lines is irrelevant.
    used += add<LinearEos>(steps_, f, materials);
    used += add<Gruneisen>(steps_, f, materials);
    used += add<SpallCutoff>(steps_, f, materials);
    used += add<LinearElastic>(steps_, f, materials);
    used += add<JohnsonCook>(steps_, f, materials);
    used += add<JohnsonCookDamage>(steps_, f, materials);

    int requested = 0;
    for (const Material& m : materials) requested += m.model_count();
    if (used != requested) throw std::logic_error("material uses a model missing from the pipeline");

    std::stable_sort(steps_.begin(), steps_.end(),
        [](const auto& a, const auto& b) { return a->phase() < b->phase(); });
}

void MaterialPipeline::run(Fields& f, Real dt) const {
    for (const auto& step : steps_) step->run(f, dt);
}

void MaterialPipeline::run(Fields& f, Real dt, Phase phase) const {
    for (const auto& step : steps_) if (step->phase() == phase) step->run(f, dt);
}

std::string MaterialPipeline::description() const {
    std::string text;
    for (const auto& step : steps_) text += (text.empty() ? "" : " > ") + std::string(step->name());
    return text;
}

} // namespace sph
