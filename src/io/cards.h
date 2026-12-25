#pragma once

#include "math/finite.h"
#include "math/real.h"
#include <cstdint>
#include <array>
#include <cmath>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>

namespace sph {

using Id = uint64_t;

inline std::string trim(std::string_view s) {
    const auto first = s.find_first_not_of(" \t\r\n");
    if (first == std::string_view::npos) return {};
    return std::string(s.substr(first, s.find_last_not_of(" \t\r\n") - first + 1));
}

inline double number(std::string s) {
    for (char& c : s) if (c == 'd' || c == 'D') c = 'E';
    size_t end = 0;
    double v = std::stod(s, &end);
    if (end != s.size() || !std::isfinite(v)) throw std::invalid_argument("invalid number");
    return v;
}

inline Id id_value(const std::string& s) {
    if (s.empty() || s.front() == '-') throw std::invalid_argument("invalid ID");
    size_t end = 0;
    Id v = std::stoull(s, &end);
    if (end != s.size() || !v) throw std::invalid_argument("invalid ID");
    return v;
}

inline Real real_value(const std::string& s) {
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

} // namespace sph
