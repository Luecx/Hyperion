#pragma once
#include "math/finite.h"
#include "math/ints.h"
#include "math/vec3.h"
#include "materials/material.h"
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
        m.add(LinearEos{E/(3*(1-2*nu))}).add(LinearElastic{E/(2*(1+nu))});
        return m;
    }
};
struct Particle {
    Vec3  position, velocity;
    Real  mass;
    Index material;

    // Kinematic boundary condition for x, y and z: NaN means that the direction is
    // free, any other value is the velocity that it keeps during the whole run
    Vec3  prescribed_velocity{nan_real, nan_real, nan_real};
};
class Model {
    std::vector<Particle> particles_;
    std::vector<Material> materials_;
public:
    Index add_material(ElasticMaterial m) { return add_material(Material(m)); }
    Index add_material(const Material& m) {
        if(materials_.size()>=size_t(std::numeric_limits<Index>::max())) throw std::length_error("too many materials");
        materials_.push_back(m); return Index(materials_.size()-1);
    }
    Index add_particle(Particle p) {
        if(!finite(p.position)||!finite(p.velocity)||!finite(p.mass)||p.mass<=0||p.material>=materials_.size())
            throw std::invalid_argument("invalid particle");
        for(Real v:p.prescribed_velocity.data)
            if(v>max_real||v<-max_real) throw std::invalid_argument("infinite prescribed velocity");
        if(particles_.size()>=size_t(std::numeric_limits<int>::max())) throw std::length_error("too many particles");
        particles_.push_back(p); return Index(particles_.size()-1);
    }
    const auto& particles() const { return particles_; }
    const auto& materials() const { return materials_; }
};
} // namespace sph
