#include "io/keyword.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <fstream>
#include <sstream>
#include <string_view>
#include <unordered_map>
#include <unordered_set>

namespace sph {
namespace {

using Id = uint64_t;

std::string trim(std::string_view s) {
    const auto first = s.find_first_not_of(" \t\r\n");
    if (first == std::string_view::npos) return {};
    return std::string(s.substr(first, s.find_last_not_of(" \t\r\n") - first + 1));
}

double number(std::string s) {
    for (char& c : s) if (c == 'd' || c == 'D') c = 'E';
    size_t end = 0;
    double v = std::stod(s, &end);
    if (end != s.size() || !std::isfinite(v)) throw std::invalid_argument("invalid number");
    return v;
}

Id id_value(const std::string& s) {
    if (s.empty() || s.front() == '-') throw std::invalid_argument("invalid ID");
    size_t end = 0;
    Id v = std::stoull(s, &end);
    if (end != s.size() || !v) throw std::invalid_argument("invalid ID");
    return v;
}

Real real_value(const std::string& s) {
    Real v = Real(number(s));
    if (!finite(v)) throw std::invalid_argument("number outside storage precision");
    return v;
}

// LS-DYNA fixed-width cards, comma-separated cards, and whitespace-separated
// records. Prefer fixed widths because adjacent numbers can touch.
template<size_t N, class Parse>
auto read_fields(const std::string& line, const std::array<int, N>& widths, Parse parse, size_t required = N) {
    std::array<std::string, N> values{};
    if (line.find(',') == std::string::npos) {
        size_t pos = 0;
        bool complete = true;
        for (size_t i = 0; i < N; ++i) {
            if (pos >= line.size()) { complete = i >= required; break; }
            values[i] = trim(std::string_view(line).substr(pos, widths[i]));
            pos += widths[i];
        }
        // Every field except the last must occupy its complete card width.
        if (complete) {
            try { return parse(values); }
            catch (const std::invalid_argument&) {}
            catch (const std::out_of_range&) {}
        }
        values = {};
        std::istringstream input(line);
        for (size_t i = 0; i < N; ++i) {
            if (!(input >> values[i])) {
                if (i < required) throw std::invalid_argument("incomplete card");
                break;
            }
        }
    } else {
        std::istringstream input(line);
        for (size_t i = 0; i < N; ++i) {
            if (!std::getline(input, values[i], ',')) {
                if (i < required) throw std::invalid_argument("incomplete card");
                break;
            }
            values[i] = trim(values[i]);
        }
    }
    return parse(values);
}

struct Element { Id node, part; Real mass; };
struct Part { Id material, eos; };
struct MaterialCard {
    Real density{}, E{}, nu{};
    bool plastic{};
    JohnsonCook strength{};
    int records{};
};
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
    std::vector<Element> elements;
    std::unordered_map<Id, Part> parts;
    std::unordered_map<Id, MaterialCard> material_cards;
    std::unordered_map<Id, Gruneisen> eos_cards;
    Id current_material = 0;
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
            if (keyword == "*END") break;
            if (keyword.rfind("*INCLUDE", 0) == 0)
                throw std::runtime_error("include files are not supported: " + path);
            if (keyword.rfind("*INITIAL_VELOCITY", 0) == 0 && keyword != "*INITIAL_VELOCITY_NODE")
                throw std::runtime_error("unsupported initial velocity keyword: " + keyword);
            if (keyword.rfind("*ELEMENT_", 0) == 0 && keyword != "*ELEMENT_SPH")
                throw std::runtime_error("unsupported element keyword: " + keyword);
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
            } else if ((keyword == "*MAT_ELASTIC" && card == 0) ||
                       (keyword == "*MAT_ELASTIC_TITLE" && card == 1)) {
                auto m = read_fields(line, std::array<int,4>{10,10,10,10}, [](const auto& a) {
                    MaterialCard result{};
                    result.density=real_value(a[1]); result.E=real_value(a[2]); result.nu=real_value(a[3]);
                    return std::make_pair(id_value(a[0]),result);
                });
                insert_unique(material_cards,m.first,m.second,"duplicate material ID");
            } else if (keyword == "*MAT_JOHNSON_COOK" || keyword == "*MAT_JOHNSON_COOK_TITLE") {
                int row = card - (keyword == "*MAT_JOHNSON_COOK_TITLE" ? 1 : 0);
                if (row == 0) {
                    auto m = read_fields(line, std::array<int,8>{10,10,10,10,10,10,10,10}, [](const auto& a) {
                        if (real_value(a[5])!=0 || real_value(a[6])!=1 || real_value(a[7])!=0)
                            throw std::invalid_argument("supported Johnson-Cook option: VP=1, RATEOP=0, DTF=0");
                        MaterialCard result{};
                        result.density=real_value(a[1]);
                        result.plastic=true;
                        result.strength.shear=real_value(a[2]);
                        result.records=1;
                        return std::make_pair(id_value(a[0]),result);
                    });
                    current_material=m.first;
                    insert_unique(material_cards,m.first,m.second,"duplicate material ID");
                } else if (row >= 1 && row <= 3) {
                    auto& m=material_cards.at(current_material);
                    auto& jc=m.strength;
                    if (row==1) {
                        read_fields(line,std::array<int,8>{10,10,10,10,10,10,10,10},[&](const auto& a){
                            jc.A=real_value(a[0]);jc.B=real_value(a[1]);jc.n=real_value(a[2]);
                            jc.C=real_value(a[3]);jc.m=real_value(a[4]);
                            jc.melt_temperature=real_value(a[5]);jc.reference_temperature=real_value(a[6]);
                            jc.reference_rate=real_value(a[7]);
                            return 0;
                        });
                    } else if (row==2) {
                        read_fields(line,std::array<int,8>{10,10,10,10,10,10,10,10},[&](const auto& a){
                            if (real_value(a[2])!=3 || real_value(a[3])!=1)
                                throw std::invalid_argument("supported Johnson-Cook option: SPALL=3, IT=1");
                            jc.heat_capacity=real_value(a[0]);jc.tensile_pressure=real_value(a[1]);
                            jc.D1=real_value(a[4]);jc.D2=real_value(a[5]);
                            jc.D3=real_value(a[6]);jc.D4=real_value(a[7]);
                            return 0;
                        });
                    } else {
                        read_fields(line,std::array<int,4>{10,10,10,10},[&](const auto& a){
                            if (real_value(a[2])!=1)
                                throw std::invalid_argument("only EROD=1 is supported");
                            jc.D5=real_value(a[0]);jc.minimum_fracture_strain=real_value(a[3]);
                            if (jc.minimum_fracture_strain==0) jc.minimum_fracture_strain=Real(1e-6);
                            return 0;
                        });
                    }
                    ++m.records;
                }
            } else if (keyword == "*EOS_GRUNEISEN" || keyword == "*EOS_GRUNEISEN_TITLE") {
                int row=card-(keyword=="*EOS_GRUNEISEN_TITLE" ? 1 : 0);
                if (row==0) {
                    auto e=read_fields(line,std::array<int,8>{10,10,10,10,10,10,10,10},[](const auto& a){
                        Gruneisen eos{real_value(a[1]),real_value(a[2]),real_value(a[3]),real_value(a[4]),
                            real_value(a[5]),real_value(a[6]),real_value(a[7])};
                        return std::make_pair(id_value(a[0]),eos);
                    });
                    insert_unique(eos_cards,e.first,e.second,"duplicate EOS ID");
                } else if (row==1) {
                    Real v0=read_fields(line,std::array<int,1>{10},[](const auto& a){return real_value(a[0]);});
                    if (v0!=1) throw std::invalid_argument("only V0=1 is supported");
                }
            } else if (keyword == "*CONTROL_TIMESTEP" && card == 0) {
                dt = read_fields(line, std::array<int,1>{10}, [](const auto& a) { return real_value(a[0]); });
            }
        } catch (const std::exception& e) {
            throw std::runtime_error(path + ":" + std::to_string(line_no) + ": " + keyword + ": " + e.what());
        }
        ++card;
    }

    if (in.bad()) throw std::runtime_error("failed reading keyword file");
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
            const auto& m = card->second;
            Index index;
            if (m.plastic) {
                const auto eos = eos_cards.find(key.eos);
                if (m.records != 4 || eos == eos_cards.end())
                    throw std::runtime_error("incomplete Johnson-Cook or Gruneisen material");
                index=model.add_johnson_cook(m.density,m.strength,eos->second);
            } else {
                if (key.eos != 0) throw std::runtime_error("EOS with elastic material is not supported");
                index=model.add_material({m.density,m.E,m.nu});
            }
            material = solver_material.emplace(key,index).first;
        }

        const Real rho = model.materials()[material->second].density;
        volume.push_back(double(e.mass) / double(rho));

        auto velocity = initial_velocities.find(e.node);
        model.add_particle({node->second,
            velocity == initial_velocities.end() ? Vec3{} : velocity->second,
            e.mass, material->second});
    }

    for (const auto& entry : initial_velocities)
        if (used_nodes.count(entry.first) == 0)
            throw std::runtime_error("initial velocity references a node without an SPH particle");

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
