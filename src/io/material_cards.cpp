#include "io/material_cards.h"
#include "model.h"

namespace sph {
namespace {

using Materials = std::unordered_map<Id, MaterialCard>;
using EosCards = std::unordered_map<Id, AddModels>;
constexpr std::array<int, 8> eight{10,10,10,10,10,10,10,10};
constexpr std::array<int, 4> four{10,10,10,10};

void elastic(const CardBlock& block, Materials& materials, EosCards&) {
    const auto card = block.read(0, four, [](const auto& a) {
        return std::make_pair(id_value(a[0]),
            ElasticMaterial{real_value(a[1]), real_value(a[2]), real_value(a[3])});
    });
    const Material m = card.second;
    if (!materials.emplace(card.first, MaterialCard{card.second.density, true, [m](Material& out) { out = m; }}).second)
        throw std::invalid_argument("duplicate material ID");
}

// Expands to independent strength, spall and damage models.
void johnson_cook(const CardBlock& block, Materials& materials, EosCards&) {
    Id id = 0;
    Real density = 0;
    JohnsonCook strength{};
    SpallCutoff spall{};
    JohnsonCookDamage damage{};
    block.read(0, eight, [&](const auto& a) {
        if (real_value(a[5])!=0 || real_value(a[6])!=1 || real_value(a[7])!=0)
            throw std::invalid_argument("supported Johnson-Cook option: VP=1, RATEOP=0, DTF=0");
        id = id_value(a[0]);
        density = real_value(a[1]);
        strength.shear = real_value(a[2]);
        return 0;
    });
    block.read(1, eight, [&](const auto& a) {
        strength.A = real_value(a[0]);
        strength.B = real_value(a[1]);
        strength.n = real_value(a[2]);
        strength.C = real_value(a[3]);
        strength.m = real_value(a[4]);
        strength.thermal.melt_temperature = real_value(a[5]);
        strength.thermal.reference_temperature = real_value(a[6]);
        strength.reference_rate = real_value(a[7]);
        return 0;
    });
    block.read(2, eight, [&](const auto& a) {
        if (real_value(a[2])!=3 || real_value(a[3])!=1)
            throw std::invalid_argument("supported Johnson-Cook option: SPALL=3, IT=1");
        strength.thermal.heat_capacity = real_value(a[0]);
        spall.tensile_pressure = real_value(a[1]);
        damage.D1 = real_value(a[4]);
        damage.D2 = real_value(a[5]);
        damage.D3 = real_value(a[6]);
        damage.D4 = real_value(a[7]);
        return 0;
    });
    block.read(3, four, [&](const auto& a) {
        if (real_value(a[2])!=1) throw std::invalid_argument("only EROD=1 is supported");
        damage.D5 = real_value(a[0]);
        const Real minimum = real_value(a[3]);
        if (minimum != 0) damage.minimum_fracture_strain = minimum;
        return 0;
    });

    // All-zero constants mean no damage model.
    const bool damaged = damage.D1!=0 || damage.D2!=0 || damage.D3!=0 || damage.D4!=0 || damage.D5!=0;
    damage.reference_rate = strength.reference_rate;
    damage.thermal = strength.thermal;

    const auto add = [=](Material& m) {
        m.add(spall).add(strength);
        if (damaged) m.add(damage);
    };
    Material check(density);
    add(check); // reports invalid parameters with the line of this card
    if (!materials.emplace(id, MaterialCard{density, false, add}).second) throw std::invalid_argument("duplicate material ID");
}

void gruneisen(const CardBlock& block, Materials&, EosCards& cards) {
    const auto card = block.read(0, eight, [](const auto& a) {
        return std::make_pair(id_value(a[0]), Gruneisen{real_value(a[1]),real_value(a[2]),
            real_value(a[3]),real_value(a[4]),real_value(a[5]),real_value(a[6]),real_value(a[7])});
    });
    const Gruneisen eos = card.second;
    if (!cards.emplace(card.first, [eos](Material& m) { m.add(eos); }).second)
        throw std::invalid_argument("duplicate EOS ID");
    if (block.rows() > 1)
        block.read(1, std::array<int,1>{10}, [](const auto& a) {
            if (real_value(a[0]) != 1) throw std::invalid_argument("only V0=1 is supported");
            return 0;
        });
}

constexpr CardParser parsers[] = {
    {"*MAT_ELASTIC", elastic},
    {"*MAT_JOHNSON_COOK", johnson_cook},
    {"*EOS_GRUNEISEN", gruneisen},
};

} // namespace

const CardParser* find_card_parser(const std::string& keyword) {
    for (const auto& parser : parsers)
        if (keyword == parser.keyword || keyword == std::string(parser.keyword) + "_TITLE") return &parser;
    return nullptr;
}

} // namespace sph
