#pragma once
#include "math/finite.h"
#include "math/ints.h"
#include "math/vec3.h"
#include "materials/material.h"
#include "materials/linear_eos.h"
#include "materials/linear_elastic.h"
#include <vector>
#include <stdexcept>
#include <limits>
namespace sph {
// Shorthand for isotropic linear elasticity: LinearEos + LinearElastic.
struct ElasticMaterial {
    Real density, E, nu;
    operator Material() const {
        if(!finite(E)||!finite(nu)||E<=0||nu<=-1||nu>=Real(0.5))
            throw std::invalid_argument("invalid elastic material");
        Material m(density);
        m.use(LinearEos{E/(3*(1-2*nu))}).use(LinearElastic{E/(2*(1+nu))});
        return m;
    }
};
struct Particle { Vec3 position, velocity; Real mass; Index material; };
class Model {
    std::vector<Particle> particles_;
    std::vector<Material> materials_;
public:
    Index add_material(ElasticMaterial m) { return add_material(Material(m)); }
    Index add_material(const Material& m) {
        m.validate();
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
