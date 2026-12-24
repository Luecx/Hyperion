#pragma once
#include "core/types.hpp"
#include <vector>
#include <stdexcept>
#include <limits>
namespace sph {
struct ElasticMaterial { Real density, E, nu; };
struct Particle { Vec3 position, velocity; Real mass; Index material; };
class Model {
    std::vector<Particle> particles_;
    std::vector<ElasticMaterial> materials_;
public:
    Index add_material(ElasticMaterial m) {
        if(!finite(m.density)||!finite(m.E)||!finite(m.nu)||m.density<=0||m.E<=0||m.nu<=-1||m.nu>=Real(0.5))
            throw std::invalid_argument("invalid elastic material");
        if(materials_.size()>=size_t(std::numeric_limits<Index>::max())) throw std::length_error("too many materials");
        materials_.push_back(m); return Index(materials_.size()-1);
    }
    Index add_particle(Particle p) {
        if(!finite(p.position)||!finite(p.velocity)||!finite(p.mass)||p.mass<=0||p.material>=materials_.size())
            throw std::invalid_argument("invalid particle");
        if(particles_.size()>=size_t(std::numeric_limits<int>::max())) throw std::length_error("too many particles");
        particles_.push_back(p); return Index(particles_.size()-1);
    }
    const auto& particles() const { return particles_; }
    const auto& materials() const { return materials_; }
};
} // namespace sph
