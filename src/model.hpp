#pragma once
#include "core/types.hpp"
#include "materials/johnson_cook.hpp"
#include "materials/gruneisen.hpp"
#include <vector>
#include <stdexcept>
#include <limits>
namespace sph {
struct ElasticMaterial { Real density, E, nu; };
struct Material {
    Real density{}, E{}, nu{};
    bool plastic{};
    JohnsonCook strength{};
    Gruneisen eos{};
};
struct Particle { Vec3 position, velocity; Real mass; Index material; };
class Model {
    std::vector<Particle> particles_;
    std::vector<Material> materials_;
public:
    Index add_material(ElasticMaterial m) {
        if(!finite(m.density)||!finite(m.E)||!finite(m.nu)||m.density<=0||m.E<=0||m.nu<=-1||m.nu>=Real(0.5))
            throw std::invalid_argument("invalid elastic material");
        if(materials_.size()>=size_t(std::numeric_limits<Index>::max())) throw std::length_error("too many materials");
        materials_.push_back({m.density,m.E,m.nu}); return Index(materials_.size()-1);
    }
    Index add_johnson_cook(Real rho, JohnsonCook jc, Gruneisen eos) {
        const Real values[] = {rho,jc.shear,jc.A,jc.B,jc.n,jc.C,jc.m,
            jc.melt_temperature,jc.reference_temperature,jc.reference_rate,jc.heat_capacity,
            jc.D1,jc.D2,jc.D3,jc.D4,jc.D5,jc.minimum_fracture_strain,jc.tensile_pressure,
            eos.c,eos.s1,eos.s2,eos.s3,eos.gamma0,eos.a,eos.e0};
        for (Real v : values)
            if (!finite(v)) throw std::invalid_argument("nonfinite material parameter");
        if (rho<=0 || jc.shear<=0 || jc.A<=0 || jc.B<0 || jc.n<=0 || jc.C<0 ||
            jc.m<=0 || jc.melt_temperature<=jc.reference_temperature ||
            jc.reference_rate<=0 || jc.heat_capacity<=0 || jc.minimum_fracture_strain<=0 ||
            jc.tensile_pressure>=0 || eos.c<=0)
            throw std::invalid_argument("invalid Johnson-Cook/Gruneisen parameters");
        if(materials_.size()>=size_t(std::numeric_limits<Index>::max()))
            throw std::length_error("too many materials");
        materials_.push_back({rho,0,0,true,jc,eos});
        return Index(materials_.size()-1);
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
