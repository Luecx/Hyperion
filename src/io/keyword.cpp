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
auto read_fields(const std::string& line, const std::array<int, N>& widths, Parse parse) {
    std::array<std::string, N> values{};
    if (line.find(',') == std::string::npos) {
        size_t pos = 0;
        bool complete = true;
        for (size_t i = 0; i < N; ++i) {
            if (pos >= line.size()) { complete = false; break; }
            values[i] = trim(std::string_view(line).substr(pos, widths[i]));
            pos += widths[i];
        }
        // Every field except the last must occupy its complete card width.
        if (complete) {
            try { return parse(values); }
            catch (const std::invalid_argument&) {}
            catch (const std::out_of_range&) {}
        }
        std::istringstream input(line);
        for (auto& v : values)
            if (!(input >> v)) throw std::invalid_argument("incomplete card");
    } else {
        std::istringstream input(line);
        for (auto& v : values) {
            if (!std::getline(input, v, ',')) throw std::invalid_argument("incomplete card");
            v = trim(v);
        }
    }
    return parse(values);
}

struct Element { Id node, part; Real mass; };

template<class Map, class K, class V>
void insert_unique(Map& map, K key, V value, const char* message) {
    if (!map.emplace(key, value).second) throw std::invalid_argument(message);
}

} // namespace

KeywordInput read_keyword(const std::string& path, Real h_override, Real dt_override) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("cannot open keyword file: " + path);

    std::unordered_map<Id, Vec3> nodes;
    std::vector<Element> elements;
    std::unordered_map<Id, Id> part_material;
    std::unordered_map<Id, Real> material_density;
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
            } else if (keyword == "*ELEMENT_SPH") {
                auto e = read_fields(line, std::array<int,3>{8,8,16}, [](const auto& a) {
                    return Element{id_value(a[0]), id_value(a[1]), real_value(a[2])};
                });
                if (e.mass <= 0) throw std::invalid_argument("SPH mass must be positive");
                elements.push_back(e);
            } else if ((keyword == "*PART" || keyword == "*PART_TITLE") && card == 1) {
                auto p = read_fields(line, std::array<int,3>{10,10,10}, [](const auto& a) {
                    return std::make_pair(id_value(a[0]), id_value(a[2]));
                });
                insert_unique(part_material, p.first, p.second, "duplicate part ID");
            } else if (((keyword == "*MAT_ELASTIC" || keyword == "*MAT_JOHNSON_COOK") && card == 0) ||
                       ((keyword == "*MAT_ELASTIC_TITLE" || keyword == "*MAT_JOHNSON_COOK_TITLE") && card == 1)) {
                auto m = read_fields(line, std::array<int,2>{10,10}, [](const auto& a) {
                    return std::make_pair(id_value(a[0]), real_value(a[1]));
                });
                if (m.second <= 0) throw std::invalid_argument("material density must be positive");
                insert_unique(material_density, m.first, m.second, "duplicate material ID");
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
    std::unordered_map<Id, Index> solver_material;
    std::unordered_set<Id> used_nodes;
    used_nodes.reserve(elements.size());
    std::vector<double> volume;
    volume.reserve(elements.size());

    for (const Element& e : elements) {
        const auto node = nodes.find(e.node);
        const auto part = part_material.find(e.part);
        if (node == nodes.end() || part == part_material.end())
            throw std::runtime_error("SPH element references missing node or part");
        if (!used_nodes.insert(e.node).second)
            throw std::runtime_error("multiple SPH elements reference one node");

        const Id mid = part->second;
        auto material = solver_material.find(mid);
        if (material == solver_material.end()) {
            const auto rho = material_density.find(mid);
            if (rho == material_density.end())
                throw std::runtime_error("missing supported material density for material " + std::to_string(mid));

            // Only mass and density are imported. A common artificial
            // elastic wave speed is used for testing the numerical solver.
            Index index = model.add_material({rho->second, Real(100) * rho->second, Real(0.25)});
            material = solver_material.emplace(mid, index).first;
        }

        const Real rho = model.materials()[material->second].density;
        volume.push_back(double(e.mass) / double(rho));

        // Geometry-only import: deck initial velocities, failure and
        // constitutive parameters are intentionally not applied.
        model.add_particle({node->second, Vec3{}, e.mass, material->second});
    }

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
