#pragma once

#include "model.hpp"
#include <string>

namespace sph {

// Geometry import for the current elastic solver.
struct KeywordInput {
    Model model;
    Real h;
    Real dt;
};

KeywordInput read_keyword(const std::string& path, Real h_override = 0, Real dt_override = 0);

} // namespace sph
