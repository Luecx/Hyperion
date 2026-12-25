#include "io/keyword.h"
#include "io/cards.h"
#include "io/material_cards.h"

#include <algorithm>
#include <cctype>
#include <fstream>
#include <unordered_map>
#include <unordered_set>

namespace sph {
namespace {

struct Element { Id node, part; Real mass; };
struct Part { Id material, eos; };
struct MaterialKey {
    Id material, eos;
    bool operator==(const MaterialKey& other) const {
        return material == other.material && eos == other.eos;
    }
};
struct MaterialKeyHash {
    size_t operator()(const MaterialKey& key) const {
        return std::hash<Id>{}(key.material) ^ (std::hash<Id>{}(key.eos) << 1);
    }
};

template<class Map, class K, class V>
void insert_unique(Map& map, K key, V value, const char* message) {
    if (!map.emplace(key, value).second) throw std::invalid_argument(message);
}

} // namespace

KeywordInput read_keyword(const std::string& path, Real h_override, Real dt_override) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("cannot open keyword file: " + path);

    std::unordered_map<Id, Vec3> nodes;
    std::unordered_map<Id, Vec3> initial_velocities;
    std::unordered_map<Id, Vec3> prescribed_velocities; // NaN: free direction
    std::vector<Element> elements;
    std::unordered_map<Id, Part> parts;
    std::unordered_map<Id, MaterialCard> material_cards;
    std::unordered_map<Id, AddModels> eos_cards;
    CardBlock block; // cards of the current *MAT or *EOS keyword
    auto finish_block = [&] {
        if (block.parser) {
            try { block.parser->parse(block, material_cards, eos_cards); }
            catch (const std::invalid_argument& e) { // whole-block errors, e.g. parameter ranges
                throw std::runtime_error(path + ":" + std::to_string(block.line_no) + ": " + block.keyword + ": " + e.what());
            }
        }
        block = {};
    };
    std::string line, keyword;
    size_t line_no = 0;
    int card = 0;
    Real dt = 0;

    while (std::getline(in, line)) {
        ++line_no;
        auto comment = line.find('$');
        if (comment != std::string::npos) line.resize(comment);
        std::string s = trim(line);
        if (s.empty()) continue;
        if (s.front() == '*') {
            keyword = s.substr(0, s.find_first_of(" ,\t"));
            for (char& c : keyword) c = char(std::toupper(static_cast<unsigned char>(c)));
            card = 0;
            finish_block();
            block = {path, keyword, find_card_parser(keyword), line_no, {}};
            if (keyword == "*END") break;
            if (keyword.rfind("*INCLUDE", 0) == 0)
                throw std::runtime_error("include files are not supported: " + path);
            if (keyword.rfind("*INITIAL_VELOCITY", 0) == 0 && keyword != "*INITIAL_VELOCITY_NODE")
                throw std::runtime_error("unsupported initial velocity keyword: " + keyword);
            if (keyword.rfind("*BOUNDARY_SPC", 0) == 0 && keyword != "*BOUNDARY_SPC_NODE")
                throw std::runtime_error("unsupported boundary condition: " + keyword);
            if (keyword.rfind("*ELEMENT_", 0) == 0 && keyword != "*ELEMENT_SPH")
                throw std::runtime_error("unsupported element keyword: " + keyword);
            continue;
        }
        if (block.parser) {
            block.lines.push_back({line, line_no});
            continue;
        }

        try {
            if (keyword == "*NODE") {
                auto p = read_fields(line, std::array<int,4>{8,16,16,16}, [](const auto& a) {
                    return std::make_pair(id_value(a[0]), Vec3{real_value(a[1]), real_value(a[2]), real_value(a[3])});
                });
                insert_unique(nodes, p.first, p.second, "duplicate node ID");
            } else if (keyword == "*INITIAL_VELOCITY_NODE") {
                auto p = read_fields(line, std::array<int,8>{10,10,10,10,10,10,10,10}, [](const auto& a) {
                    const Id id = id_value(a[0]);
                    Vec3 velocity{real_value(a[1]), real_value(a[2]), real_value(a[3])};
                    for (size_t k = 4; k < a.size(); ++k)
                        if (!a[k].empty() && real_value(a[k]) != 0)
                            throw std::invalid_argument("only translational velocity in global coordinates is supported");
                    return std::make_pair(id, velocity);
                }, 4);
                insert_unique(initial_velocities, p.first, p.second, "duplicate initial velocity node ID");
            } else if (keyword == "*BOUNDARY_SPC_NODE") {
                // NID, CID, DOFX, DOFY, DOFZ, DOFRX, DOFRY, DOFRZ: 1 locks a direction.
                // The rotations have no effect, because SPH particles do not rotate.
                auto p = read_fields(line, std::array<int,8>{10,10,10,10,10,10,10,10}, [](const auto& a) {
                    const Id id = id_value(a[0]);
                    if (!a[1].empty() && real_value(a[1]) != 0)
                        throw std::invalid_argument("only constraints in global coordinates are supported");
                    Vec3 velocity{nan_real, nan_real, nan_real};
                    for (size_t k = 2; k < a.size(); ++k) {
                        const Real locked = a[k].empty() ? Real(0) : real_value(a[k]);
                        if (locked != 0 && locked != 1) throw std::invalid_argument("constraint must be 0 or 1");
                        if (locked == 1 && k < 5) velocity[int(k) - 2] = 0;
                    }
                    return std::make_pair(id, velocity);
                }, 3);
                // Several cards for one node lock all their directions together
                const auto [entry, created] = prescribed_velocities.insert(p);
                if (!created)
                    for (int k = 0; k < 3; ++k)
                        if (finite(p.second[k])) entry->second[k] = p.second[k];
            } else if (keyword == "*ELEMENT_SPH") {
                auto e = read_fields(line, std::array<int,3>{8,8,16}, [](const auto& a) {
                    return Element{id_value(a[0]), id_value(a[1]), real_value(a[2])};
                });
                if (e.mass <= 0) throw std::invalid_argument("SPH mass must be positive");
                elements.push_back(e);
            } else if ((keyword == "*PART" || keyword == "*PART_TITLE") && card == 1) {
                auto p = read_fields(line, std::array<int,3>{10,10,10}, [](const auto& a) {
                    return std::make_pair(id_value(a[0]), Part{id_value(a[2]),0});
                });
                try {
                    p.second.eos = read_fields(line, std::array<int,4>{10,10,10,10}, [](const auto& a) {
                        return a[3] == "0" ? Id(0) : id_value(a[3]);
                    });
                } catch (const std::invalid_argument&) {}
                insert_unique(parts, p.first, p.second, "duplicate part ID");
            } else if (keyword == "*CONTROL_TIMESTEP" && card == 0) {
                dt = read_fields(line, std::array<int,1>{10}, [](const auto& a) { return real_value(a[0]); });
            }
        } catch (const std::exception& e) {
            throw std::runtime_error(path + ":" + std::to_string(line_no) + ": " + keyword + ": " + e.what());
        }
        ++card;
    }

    if (in.bad()) throw std::runtime_error("failed reading keyword file");
    finish_block();
    if (elements.empty()) throw std::runtime_error("no *ELEMENT_SPH entries");
    if (h_override < 0 || !finite(h_override) || dt_override < 0 || !finite(dt_override))
        throw std::invalid_argument("invalid h or dt override");

    Model model;
    std::unordered_map<MaterialKey, Index, MaterialKeyHash> solver_material;
    std::unordered_set<Id> used_nodes;
    used_nodes.reserve(elements.size());
    std::vector<double> volume;
    volume.reserve(elements.size());

    for (const Element& e : elements) {
        const auto node = nodes.find(e.node);
        const auto part = parts.find(e.part);
        if (node == nodes.end() || part == parts.end())
            throw std::runtime_error("SPH element references missing node or part");
        if (!used_nodes.insert(e.node).second)
            throw std::runtime_error("multiple SPH elements reference one node");

        const MaterialKey key{part->second.material,part->second.eos};
        auto material = solver_material.find(key);
        if (material == solver_material.end()) {
            const auto card = material_cards.find(key.material);
            if (card == material_cards.end())
                throw std::runtime_error("missing supported material " + std::to_string(key.material));
            Material m(card->second.density);
            if (card->second.has_eos) {
                if (key.eos != 0) throw std::runtime_error("material does not accept a separate EOS");
            } else {
                const auto eos = eos_cards.find(key.eos);
                if (eos == eos_cards.end())
                    throw std::runtime_error("missing EOS for material " + std::to_string(key.material));
                eos->second(m);
            }
            card->second.add(m);
            const Index index = model.add_material(m);
            material = solver_material.emplace(key,index).first;
        }

        const Real rho = model.materials()[material->second].density();
        volume.push_back(double(e.mass) / double(rho));

        auto velocity = initial_velocities.find(e.node);
        Particle particle{node->second,
            velocity == initial_velocities.end() ? Vec3{} : velocity->second,
            e.mass, material->second};
        const auto prescribed = prescribed_velocities.find(e.node);
        if (prescribed != prescribed_velocities.end()) particle.prescribed_velocity = prescribed->second;
        model.add_particle(particle);
    }

    for (const auto& entry : initial_velocities)
        if (used_nodes.count(entry.first) == 0)
            throw std::runtime_error("initial velocity references a node without an SPH particle");
    for (const auto& entry : prescribed_velocities)
        if (used_nodes.count(entry.first) == 0)
            throw std::runtime_error("boundary condition references a node without an SPH particle");

    auto middle = volume.begin() + volume.size() / 2;
    std::nth_element(volume.begin(), middle, volume.end());
    Real h = h_override > 0 ? h_override : Real(1.3 * std::cbrt(*middle));
    if (dt_override > 0) dt = dt_override;
    else if (dt <= 0) dt = Real(0.01) * h;
    if (!finite(h) || h <= 0 || !finite(dt) || dt <= 0)
        throw std::runtime_error("invalid h or dt");
    return {std::move(model), h, dt};
}

} // namespace sph
